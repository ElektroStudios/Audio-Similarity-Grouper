"""Audio decoding (bit-exact with librosa 0.11), preprocessing and the inference service."""

import shutil
import subprocess
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest

from audio_similarity_grouper import audio
from audio_similarity_grouper.audio import (InferenceService, SilentTrackError, decode_mono_16k,
                                            load_and_normalize_audio, parse_ffmpeg_duration,
                                            parse_ffmpeg_stream_info, preprocess_waveform, select_engine)
from audio_similarity_grouper.cache_db import AudioParams

sf = pytest.importorskip("soundfile")
try:  # librosa is only the REFERENCE for the bit-exactness tests; the application does not need it.
    import librosa
except ImportError:  # pragma: no cover
    librosa = None
needs_librosa_011 = pytest.mark.skipif(librosa is None or librosa.__version__.split(".")[:2] != ["0", "11"],
                                       reason="The reference implementation is librosa 0.11")
SR = 16000
HAS_FFMPEG = shutil.which("ffmpeg") is not None
FORMATS = {"mp3": ["-c:a", "libmp3lame"], "flac": [], "ogg": ["-c:a", "libvorbis"], "opus": ["-c:a", "libopus"],
           "aiff": [], "wav": [], "m4a": ["-c:a", "aac"], "alac.m4a": ["-c:a", "alac"], "aac": ["-c:a", "aac"],
           "wma": ["-c:a", "wmav2"], "wv": ["-c:a", "wavpack"], "tta": ["-c:a", "tta"], "ac3": ["-c:a", "ac3"],
           "mp2": ["-c:a", "mp2"], "mka": ["-c:a", "libvorbis"]}


def tone(seconds: float, amp: float = 0.5, freq: float = 440.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture(scope="module")
def stereo_source(tmp_path_factory):
    d = tmp_path_factory.mktemp("decode")
    t = np.arange(int(6 * 44100)) / 44100
    left = 0.3 * np.sin(2 * np.pi * 330 * t) + np.random.default_rng(0).normal(0, 0.05, t.size)
    right = 0.2 * np.sin(2 * np.pi * 523 * t) + np.random.default_rng(1).normal(0, 0.05, t.size)
    src = d / "source.wav"
    sf.write(src, np.stack([left, right], axis=1).astype(np.float32), 44100, subtype="PCM_16")
    return src


@pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg is required to create the test files")
@needs_librosa_011
@pytest.mark.parametrize("ext", list(FORMATS))
def test_decoder_is_bit_identical_to_librosa_011(stereo_source, ext):
    out = stereo_source.with_name(f"test.{ext}")
    proc = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(stereo_source),
                           *FORMATS[ext], str(out)], capture_output=True)
    if proc.returncode != 0:
        pytest.skip(f"FFmpeg cannot encode {ext} here")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference, _ = librosa.load(str(out), sr=SR, mono=True, dtype=np.float32)
    decoded = decode_mono_16k(out, "ffmpeg")
    assert decoded.dtype == reference.dtype and decoded.shape == reference.shape
    assert np.array_equal(decoded, reference)


def _trim_signals():
    rng = np.random.default_rng(42)
    noise = lambda n, amp: (rng.normal(0, amp, n)).astype(np.float32)  # noqa: E731
    fade = np.concatenate([np.zeros(8000), tone(3) * np.linspace(0, 1, 48000), tone(2),
                           tone(3) * np.linspace(1, 0, 48000), np.zeros(5000)]).astype(np.float32)
    yield "fades with digital silence", fade
    # A noise floor right around the thresholds makes every frame decision depend on exact rounding.
    for db in (20, 40, 60, 80):
        floor = 0.5 * 10 ** (-db / 20)
        yield f"noise floor at -{db} dB", np.concatenate([noise(30000, floor), tone(2), noise(41234, floor)])
    yield "music-like 4 minutes", (noise(240 * SR, 0.1) * (1 + np.sin(np.arange(240 * SR) / 9000))).astype(
        np.float32)
    for n in (1, 7, 511, 512, 513, 2047, 2048, 2049, 1024 * 512, 1024 * 512 + 1, 1025 * 512 - 1, 2047 * 512):
        yield f"length {n}", noise(n, 0.3) * np.linspace(0, 1, n, dtype=np.float32) ** 3
    yield "float64 input", np.concatenate([np.zeros(3000), tone(1).astype(np.float64)])
    yield "strided view input", np.concatenate([noise(9000, 0.001), tone(2), noise(9000, 0.001)])[::2]


@needs_librosa_011
@pytest.mark.parametrize("top_db", [20, 40, 60, 80])
def test_trim_is_bit_identical_to_librosa_011(top_db):
    from audio_similarity_grouper.audio import frame_rms, trim_silence
    for label, y in _trim_signals():
        ref_rms = librosa.feature.rms(y=y)[0]
        assert np.array_equal(frame_rms(y), ref_rms), label
        ref, ref_idx = librosa.effects.trim(y, top_db=top_db)
        got, idx = trim_silence(y, top_db)
        assert tuple(int(i) for i in ref_idx) == idx, f"{label}: {ref_idx} != {idx}"
        assert got.dtype == ref.dtype and np.array_equal(got, ref), label


@needs_librosa_011
@pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg is required to create the test files")
def test_full_preprocessing_matches_the_original_librosa_pipeline(stereo_source, tmp_path):
    """decode + trim + centre slice + RMS normalization == the same steps done with librosa 0.11 (reference)."""
    quiet = tmp_path / "quiet_edges.flac"
    y, _ = librosa.load(str(stereo_source), sr=44100, mono=False)
    edges = np.zeros((2, 44100), np.float32)
    sf.write(quiet, np.concatenate([edges, y, edges], axis=1).T, 44100)
    for path in (stereo_source, quiet):
        for params in (AudioParams("m", 3, 40, True), AudioParams("m", 0, 30, False)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wav, _ = librosa.load(str(path), sr=SR, mono=True)
            wav, _ = librosa.effects.trim(wav, top_db=params.effective_trim_db)
            if params.sample_duration_sec > 0 and wav.size > params.sample_duration_sec * SR:
                start = (wav.size - params.sample_duration_sec * SR) // 2
                wav = wav[start:start + params.sample_duration_sec * SR]
            if params.enable_rms_normalization:
                active = wav[np.abs(wav) > 1e-3]
                gain = min(0.1 / float(np.sqrt(np.mean(active ** 2))), 1.0 / (float(np.max(np.abs(wav))) + 1e-6))
                wav = wav * gain
            got = load_and_normalize_audio(path, params, "ffmpeg")
            assert np.array_equal(got, wav.astype(np.float32)), (path.name, params)


def test_trim_memory_stays_small_for_long_tracks():
    import tracemalloc
    from audio_similarity_grouper.audio import trim_silence
    y = np.random.default_rng(5).normal(0, 0.2, 10 * 60 * SR).astype(np.float32)  # 10 minutes
    tracemalloc.start()
    trim_silence(y, 40)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 16 * 1024 * 1024, f"{peak / 1024 / 1024:.1f} MB"  # librosa needs ~190 MB here


def test_application_does_not_import_librosa_at_run_time():
    code = ("import sys, numpy as np; from audio_similarity_grouper.audio import preprocess_waveform; "
            "from audio_similarity_grouper.cache_db import AudioParams; "
            "preprocess_waveform(np.ones(48000, np.float32) * 0.3, AudioParams('m', 1, 40, True)); "
            "import audio_similarity_grouper.tasks, audio_similarity_grouper.clustering; "
            "bad = [m for m in ('librosa', 'numba', 'llvmlite', 'audioread', 'tensorflow') if m in sys.modules]; "
            "print(','.join(bad)); sys.exit(1 if bad else 0)")
    proc = subprocess.run([__import__("sys").executable, "-c", code], capture_output=True, text=True,
                          cwd=str(Path(audio.__file__).resolve().parents[1]))
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_resampling_and_mono_without_ffmpeg(tmp_path):
    path = tmp_path / "x.wav"
    sf.write(path, np.stack([tone(2, sr=48000), tone(2, 0.2, 660, sr=48000)], axis=1), 48000)
    y = decode_mono_16k(path, ffmpeg_exe=None)
    assert y.dtype == np.float32 and y.size == 32000


def test_ffmpeg_info_parsing_matches_audioread():
    info = ("duration: 00:04:10.52, start: 0.000000, bitrate: 256 kb/s"
            "stream #0:0(und): audio: aac (lc) (mp4a / 0x6134706d), 44100 hz, stereo, fltp, 255 kb/s")
    assert parse_ffmpeg_stream_info(info) == (44100, 2)
    assert parse_ffmpeg_stream_info("audio: ac3, 48000 hz, 5.1(side), fltp") == (48000, 6)
    assert parse_ffmpeg_stream_info("audio: pcm, 8000 hz, mono, s16") == (8000, 1)
    assert parse_ffmpeg_stream_info("audio: weird") == (0, 0)
    assert parse_ffmpeg_duration(info) == pytest.approx(250.52)


def test_undecodable_file_raises(tmp_path):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio at all" * 100)
    with pytest.raises(Exception):
        decode_mono_16k(bad, shutil.which("ffmpeg"))


def test_trim_center_slice_and_rms(tmp_path):
    sr_in = 44100
    sig = np.concatenate([np.zeros(2 * sr_in), tone(10, 0.02, sr=sr_in), np.zeros(2 * sr_in)]).astype(np.float32)
    path = tmp_path / "track.wav"
    sf.write(path, np.stack([sig, sig], axis=1), sr_in)
    full = load_and_normalize_audio(path, AudioParams("m", 0, 40, False))
    assert full.dtype == np.float32 and abs(full.size / SR - 10.0) < 0.3
    sliced = load_and_normalize_audio(path, AudioParams("m", 4, 40, True))
    assert sliced.size == 4 * SR
    active = sliced[np.abs(sliced) > 1e-3]
    assert abs(float(np.sqrt(np.mean(active ** 2))) - 0.1) < 0.01
    assert float(np.max(np.abs(sliced))) <= 1.0
    untrimmed = load_and_normalize_audio(path, AudioParams("m", 0, 0, False))
    assert abs(untrimmed.size / SR - 14.0) < 0.05


def test_silent_and_empty_tracks_raise():
    with pytest.raises(SilentTrackError):
        preprocess_waveform(np.zeros(0, np.float32), AudioParams("m", 10, 40, True))
    with pytest.raises(SilentTrackError):
        preprocess_waveform(np.zeros(SR * 3, np.float32), AudioParams("m", 10, 40, True))
    with pytest.raises(ValueError):
        preprocess_waveform(tone(1), AudioParams("m", -1, 0, False))
    assert preprocess_waveform(np.zeros(SR, np.float32), AudioParams("m", 0, 0, False)).size == SR


# ------------------------------------------------------------------ inference engines
class _CountingEngine:
    loads = 0
    threads: set = set()
    name = "Counting"

    def __init__(self, *_):
        pass

    def load(self):
        _CountingEngine.loads += 1
        _CountingEngine.threads.add(threading.current_thread().name)

    def embed(self, waveform):
        _CountingEngine.threads.add(threading.current_thread().name)
        return np.full(1024, float(np.mean(waveform)), np.float32)


def test_inference_service_loads_once_and_runs_in_one_persistent_thread(monkeypatch):
    monkeypatch.setattr(audio, "select_engine", lambda pref, model_id, reserve=True: _CountingEngine())
    monkeypatch.setattr(InferenceService, "_engine", None)
    monkeypatch.setattr(InferenceService, "_key", None)
    results = []

    def task():
        service = InferenceService.acquire("auto", "model")
        results.append(service.embed(np.ones(10, np.float32))[0])

    for _ in range(3):  # Three tasks, each one in a NEW thread (like three GUI tasks).
        t = threading.Thread(target=task)
        t.start()
        t.join()
    assert _CountingEngine.loads == 1 and results == [1.0, 1.0, 1.0]
    assert len(_CountingEngine.threads) == 1 and next(iter(_CountingEngine.threads)).startswith("yamnet-inference")


def test_changing_the_memory_option_reloads_the_onnx_session(monkeypatch, tmp_path):
    model = tmp_path / "yamnet.onnx"
    model.write_bytes(b"x")
    loads = []
    monkeypatch.setattr(audio, "find_onnx_model", lambda: model)
    monkeypatch.setattr(audio, "module_available", lambda name: True)
    monkeypatch.setattr(audio.OnnxYamnetEngine, "load", lambda self: loads.append(self.reserve_memory))
    monkeypatch.setattr(InferenceService, "_engine", None)
    monkeypatch.setattr(InferenceService, "_key", None)
    assert InferenceService.acquire("auto", "google/yamnet/tensorFlow2/yamnet").engine_name == "ONNX Runtime"
    InferenceService.acquire("auto", "google/yamnet/tensorFlow2/yamnet")
    low = InferenceService.acquire("auto", "google/yamnet/tensorFlow2/yamnet", reserve_memory=False)
    assert loads == [True, False] and low.engine_name == "ONNX Runtime (lower memory)"


@pytest.mark.skipif(audio.find_onnx_model() is None, reason="assets/yamnet.onnx is created by build.py")
def test_onnx_memory_option_gives_bit_identical_fingerprints(stereo_source):
    wav = load_and_normalize_audio(stereo_source, AudioParams("m", 180, 40, True))
    engines = [audio.OnnxYamnetEngine(audio.find_onnx_model(), reserve) for reserve in (True, False)]
    for engine in engines:
        engine.load()
    first, second = (e.embed(wav) for e in engines)
    assert first.shape == (1024,) and np.array_equal(first, second)


def test_engine_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(audio, "find_onnx_model", lambda: None)
    monkeypatch.setattr(audio, "module_available", lambda name: False)
    with pytest.raises(RuntimeError, match="No inference engine"):
        select_engine("auto", "google/yamnet/tensorFlow2/yamnet")
    with pytest.raises(RuntimeError, match="was not found"):
        select_engine("onnx", "google/yamnet/tensorFlow2/yamnet")
    model = tmp_path / "yamnet.onnx"
    model.write_bytes(b"x")
    (tmp_path / "yamnet.onnx.json").write_text('{"source_model_id": "google/yamnet/tensorFlow2/yamnet"}')
    monkeypatch.setattr(audio, "find_onnx_model", lambda: model)
    monkeypatch.setattr(audio, "module_available", lambda name: True)
    assert isinstance(select_engine("auto", "google/yamnet/tensorFlow2/yamnet"), audio.OnnxYamnetEngine)
    assert isinstance(select_engine("tensorflow", "google/yamnet/tensorFlow2/yamnet"), audio.TensorFlowYamnetEngine)
    assert isinstance(select_engine("auto", "other/model"), audio.TensorFlowYamnetEngine)  # ONNX is model-specific.
