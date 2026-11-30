"""
Audio decoding/preprocessing and YAMNet inference.

Decoding reproduces librosa 0.11's ``librosa.load(path, sr=16000, mono=True, dtype=float32)`` BIT FOR BIT
(soundfile first, then FFmpeg exactly like audioread's FFmpeg backend), but reads in blocks and downmixes to
mono on the fly, so a stereo 44.1 kHz file needs roughly half the memory. Silence trimming reproduces
``librosa.effects.trim()`` bit for bit too, processing the frames in blocks instead of allocating a
(2,048 x frames) matrix for the whole file (about 150 MB for a 10-minute file).

Being bit-exact keeps every fingerprint already stored in the database valid. librosa itself is not needed at
run time (it pulls numba and llvmlite: about 60 MB of memory and 200 MB on disk); the test suite still uses it
to prove the equivalence.

Inference runs in ONE persistent thread that owns ONE model instance for the whole process lifetime
(ONNX Runtime or TensorFlow), instead of loading a new model for every task.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

from .cache_db import AudioParams
from .settings import EMBEDDING_DIMENSIONS, TARGET_SAMPLE_RATE, app_base_dir

# Silence TensorFlow INFO/WARNING noise while keeping oneDNN CPU optimizations active.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

DIGITAL_SILENCE_PEAK = 1e-4  # -80 dBFS
TRIM_FRAME_LENGTH = 2048  # librosa.effects.trim() defaults
TRIM_HOP_LENGTH = 512
TRIM_AMIN = 1e-05  # librosa.amplitude_to_db() default
TRIM_BLOCK_FRAMES = 1024  # ~8 MB of temporary memory per block
DECODE_BLOCK_FRAMES = 262_144  # ~6 seconds at 44.1 kHz per read call
FFMPEG_READ_BYTES = 1 << 20
ONNX_MODEL_FILE = "yamnet.onnx"
ONNX_METADATA_FILE = "yamnet.onnx.json"
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class SilentTrackError(ValueError):
    """Raised when a file decodes to silence (or nothing) after trimming."""


class AudioDecodeError(RuntimeError):
    """Raised when a file cannot be decoded by libsndfile nor FFmpeg."""


# ==============================================================================
# DECODING (bit-exact with librosa 0.11, memory-lean)
# ==============================================================================
class _MonoBuffer:
    """Growable float32 buffer that receives already-downmixed blocks."""

    def __init__(self, capacity: int):
        import numpy as np
        self._np = np
        self.data = np.empty(max(int(capacity), 1), dtype=np.float32)
        self.size = 0

    def extend(self, block) -> None:
        n = block.shape[0]
        if self.size + n > self.data.shape[0]:
            new_cap = max(self.size + n, int(self.data.shape[0] * 1.5) + 1)
            grown = self._np.empty(new_cap, dtype=self._np.float32)
            grown[:self.size] = self.data[:self.size]
            self.data = grown
        self.data[self.size:self.size + n] = block
        self.size += n

    def result(self):
        view = self.data[:self.size]
        # Release the unused capacity when it is significant.
        return view.copy() if self.size < 0.9 * self.data.shape[0] else view


def _downmix(block_frames_by_channels):
    """
    Downmixes a (frames, channels) block exactly like librosa 0.11: ``np.mean(y.T, axis=0)``.
    Per-sample averaging is independent of the block size, so block-wise results are bit-identical.
    """
    import numpy as np
    if block_frames_by_channels.ndim == 1:
        return block_frames_by_channels
    y = block_frames_by_channels.T
    return np.mean(y, axis=tuple(range(y.ndim - 1)))


def _decode_with_soundfile(path: Path):
    import soundfile as sf
    with sf.SoundFile(str(path)) as f:
        sr = f.samplerate
        remaining = f.frames  # librosa reads exactly 'frames' frames (soundfile read(frames=-1)).
        buf = _MonoBuffer(remaining if remaining > 0 else DECODE_BLOCK_FRAMES)
        while remaining > 0:
            wanted = min(DECODE_BLOCK_FRAMES, remaining)
            block = f.read(frames=wanted, dtype="float32", always_2d=False)
            got = block.shape[0]
            if got == 0:
                break
            buf.extend(_downmix(block))
            remaining -= got
            if got < wanted:
                break
    return buf.result(), sr


def parse_ffmpeg_duration(info: str) -> float:
    """Duration in seconds from FFmpeg's 'Duration: HH:MM:SS.xx' line (0 when unknown)."""
    match = re.search(r"duration: (\d+):(\d+):(\d+(?:\.\d+)?)", info)
    if not match:
        return 0.0
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))


def parse_ffmpeg_stream_info(info: str) -> tuple[int, int]:
    """Parses '(samplerate, channels)' from FFmpeg's stderr exactly like audioread's FFmpeg backend."""
    match = re.search(r"(\d+) hz", info)
    samplerate = int(match.group(1)) if match else 0
    match = re.search(r"hz, ([^,]+),", info)
    if match:
        mode = match.group(1)
        if mode == "stereo":
            channels = 2
        else:
            cmatch = re.match(r"(\d+)\.?(\d)?", mode)
            channels = sum(map(int, cmatch.group().split("."))) if cmatch else 1
    else:
        channels = 0
    return samplerate, channels


def _decode_with_ffmpeg(path: Path, ffmpeg_exe: str | None):
    """Runs 'ffmpeg -i <file> -f s16le -' (the exact audioread command) and downmixes on the fly."""
    import numpy as np
    exe = ffmpeg_exe or "ffmpeg"
    try:
        proc = subprocess.Popen([exe, "-i", str(path), "-f", "s16le", "-"], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
    except OSError as ex:
        raise AudioDecodeError(f"FFmpeg could not be started ({exe}): {ex}") from ex

    info: dict = {}
    ready = threading.Event()
    tail: list[str] = []

    def read_stderr() -> None:
        parts: list[str] = []
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf8", "ignore").strip().lower()
            tail.append(line)
            del tail[:-8]
            if ready.is_set():
                continue
            if "no such file" in line:
                info["error"] = "File not found."
                ready.set()
            elif "invalid data found" in line:
                info["error"] = "Invalid or unsupported audio data."
                ready.set()
            elif "duration:" in line:
                parts.append(line)
            elif "audio:" in line:
                parts.append(line)
                joined = "".join(parts)
                info["samplerate"], info["channels"] = parse_ffmpeg_stream_info(joined)
                info["duration"] = parse_ffmpeg_duration(joined)
                ready.set()
        ready.set()

    reader = threading.Thread(target=read_stderr, daemon=True, name="ffmpeg-stderr")
    reader.start()
    try:
        ready.wait(120)
        if "error" in info or not info.get("samplerate") or not info.get("channels"):
            proc.kill()
            detail = info.get("error") or (tail[-1] if tail else "no audio stream found")
            raise AudioDecodeError(f"FFmpeg could not decode the file: {detail}")
        sr, channels = info["samplerate"], info["channels"]
        frame_bytes = 2 * channels
        scale = 1.0 / float(1 << 15)  # librosa.util.buf_to_float for 16-bit PCM
        estimated = int(info.get("duration", 0.0) * sr) + sr  # Pre-size from the reported duration.
        buf = _MonoBuffer(estimated if estimated > sr else sr * 30)
        pending = b""
        while True:
            chunk = proc.stdout.read(FFMPEG_READ_BYTES)
            if not chunk:
                break
            data = pending + chunk
            usable = len(data) - (len(data) % frame_bytes)
            pending = data[usable:]
            if usable:
                samples = scale * np.frombuffer(data[:usable], "<i2").astype(np.float32)
                buf.extend(samples if channels == 1 else _downmix(samples.reshape((-1, channels))))
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
        reader.join(timeout=5)
    if buf.size == 0:
        raise AudioDecodeError(f"FFmpeg produced no audio samples: {tail[-1] if tail else 'unknown error'}")
    return buf.result(), sr


def resample_to_target(y, orig_sr: int):
    """Exact replica of librosa 0.11 ``resample(y, orig_sr, 16000, res_type='soxr_hq')`` for mono input."""
    import numpy as np
    import soxr
    if orig_sr == TARGET_SAMPLE_RATE:
        return y
    ratio = float(TARGET_SAMPLE_RATE) / orig_sr
    n_samples = int(np.ceil(y.shape[-1] * ratio))
    y_hat = soxr.resample(y, orig_sr, TARGET_SAMPLE_RATE, quality="soxr_hq")
    if y_hat.shape[-1] > n_samples:
        y_hat = y_hat[..., :n_samples]
    elif y_hat.shape[-1] < n_samples:
        y_hat = np.pad(y_hat, (0, n_samples - y_hat.shape[-1]), mode="constant")
    return np.asarray(y_hat, dtype=y.dtype)


def decode_mono_16k(path: Path, ffmpeg_exe: str | None = None):
    """Decodes any supported file to 16 kHz mono float32 (bit-exact with librosa 0.11's load)."""
    import numpy as np
    import soundfile as sf
    try:
        y, sr = _decode_with_soundfile(Path(path))
    except sf.SoundFileRuntimeError:
        y, sr = _decode_with_ffmpeg(Path(path), ffmpeg_exe)
    if y.size and not np.isfinite(y).all():
        raise AudioDecodeError("The decoded audio contains invalid (non-finite) samples.")
    return resample_to_target(y, sr)


def preprocess_waveform(waveform, params: AudioParams):
    """
    Applies silence trimming, center slicing and gated RMS normalization to a 16 kHz mono waveform.
    The RMS normalization only changes the in-memory copy used for analysis; audio files are never modified.
    """
    import numpy as np

    if params.sample_duration_sec < 0:
        raise ValueError("The sample duration must be 0 (whole file) or a positive number of seconds.")
    if waveform.size == 0:
        raise SilentTrackError("The decoded audio is empty.")

    if params.effective_trim_db > 0:
        # Trimming is relative to the track's own peak, so pure digital silence (all zeros / below
        # -80 dBFS) would survive it and be fingerprinted as music.
        if float(np.max(np.abs(waveform))) < DIGITAL_SILENCE_PEAK:
            raise SilentTrackError("The file is digital silence (peak below -80 decibels full scale).")
        waveform, _ = trim_silence(waveform, params.effective_trim_db)
        if waveform.size == 0:
            raise SilentTrackError("The file contains only silence after trimming.")

    if params.sample_duration_sec > 0:
        max_samples = params.sample_duration_sec * TARGET_SAMPLE_RATE
        if waveform.size > max_samples:
            start = (waveform.size - max_samples) // 2
            waveform = waveform[start:start + max_samples]

    if params.enable_rms_normalization:
        active = waveform[np.abs(waveform) > 1e-3]
        if active.size > 0:
            rms = float(np.sqrt(np.mean(active ** 2)))
            if rms > 1e-6:
                gain = min(0.1 / rms, 1.0 / (float(np.max(np.abs(waveform))) + 1e-6))
                waveform = waveform * gain
    return waveform.astype(np.float32, copy=False)


def frame_rms(y):
    """
    Exact replica of librosa 0.11 ``feature.rms(y=y, frame_length=2048, hop_length=512)`` (center=True,
    constant padding, float32) for a mono signal. Returns shape (frames,).

    librosa pads a copy of the whole signal and squares a (2,048 x frames) matrix at once. Here every block of
    frames gets its own small zero-padded segment and the same strided (frame_length, frames) view, so each
    frame is reduced from identical values with identical memory layout (hence identical rounding) while
    the temporary memory stays around 10 MB whatever the file length.
    """
    import numpy as np
    from numpy.lib.stride_tricks import as_strided

    length, hop, pad = y.shape[-1], TRIM_HOP_LENGTH, TRIM_FRAME_LENGTH // 2
    n_frames = 1 + (length + 2 * pad - TRIM_FRAME_LENGTH) // hop
    out = np.empty(n_frames, dtype=np.float32)
    for first in range(0, n_frames, TRIM_BLOCK_FRAMES):
        count = min(TRIM_BLOCK_FRAMES, n_frames - first)
        seg_start = first * hop - pad  # In unpadded sample coordinates (negative = left padding).
        segment = np.zeros((count - 1) * hop + TRIM_FRAME_LENGTH, dtype=y.dtype)
        lo, hi = max(seg_start, 0), min(seg_start + segment.size, length)
        if hi > lo:
            segment[lo - seg_start:hi - seg_start] = y[lo:hi]
        step = segment.strides[0]
        frames = as_strided(segment, shape=(TRIM_FRAME_LENGTH, count), strides=(step, step * hop),
                            writeable=False)
        power = np.mean(np.square(frames, dtype=np.float32), axis=-2, keepdims=True)
        out[first:first + count] = np.sqrt(power)[0]
    return out


def trim_silence(y, top_db: float):
    """
    Exact replica of librosa 0.11 ``effects.trim(y, top_db=top_db)`` for a mono float32 signal
    (ref=np.max, frame_length=2048, hop_length=512). Returns (trimmed, (start, end)).
    """
    import numpy as np

    # amplitude_to_db(rms, ref=np.max, amin=1e-5, top_db=None), operation by operation.
    magnitude = np.abs(frame_rms(y))
    ref_value = np.max(magnitude)
    power = np.square(magnitude, out=magnitude)
    amin, ref_power = TRIM_AMIN ** 2, ref_value ** 2
    log_spec = 10.0 * np.log10(np.maximum(amin, power))
    log_spec -= 10.0 * np.log10(np.maximum(amin, ref_power))
    nonzero = np.flatnonzero(log_spec > -top_db)
    if nonzero.size > 0:
        start = int((np.asanyarray(nonzero[0]) * TRIM_HOP_LENGTH).astype(int))
        end = min(y.shape[-1], int((np.asanyarray(nonzero[-1] + 1) * TRIM_HOP_LENGTH).astype(int)))
    else:
        start, end = 0, 0
    return y[..., start:end], (start, end)


def load_and_normalize_audio(file_path: Path, params: AudioParams, ffmpeg_exe: str | None = None):
    """Decodes a file and applies preprocess_waveform()."""
    return preprocess_waveform(decode_mono_16k(file_path, ffmpeg_exe), params)


# ==============================================================================
# INFERENCE ENGINES
# ==============================================================================
class Embedder(Protocol):
    def load(self) -> None: ...
    def embed(self, waveform): ...


def onnx_model_search_paths() -> list[Path]:
    paths = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        paths.append(Path(meipass) / "assets" / ONNX_MODEL_FILE)
    paths.append(app_base_dir() / "assets" / ONNX_MODEL_FILE)
    return paths


def find_onnx_model() -> Path | None:
    for p in onnx_model_search_paths():
        if p.is_file():
            return p
    return None


def read_onnx_metadata(model_path: Path) -> dict:
    meta = Path(model_path).with_name(ONNX_METADATA_FILE)
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def module_available(name: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class OnnxYamnetEngine:
    """
    YAMNet on ONNX Runtime. 'reserve_memory' keeps ONNX Runtime's CPU memory arena: buffers are reused between
    files (about 15% faster) at the cost of roughly 300 MB that stay reserved. Fingerprints are bit-identical
    either way.
    """

    def __init__(self, model_path: Path, reserve_memory: bool = True):
        self.model_path = Path(model_path)
        self.reserve_memory = bool(reserve_memory)
        self.name = "ONNX Runtime" if self.reserve_memory else "ONNX Runtime (lower memory)"
        self._session = None

    def load(self) -> None:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_mem_pattern = False  # Input lengths vary between tracks.
        options.enable_cpu_mem_arena = self.reserve_memory
        options.log_severity_level = 3
        self._session = ort.InferenceSession(str(self.model_path), sess_options=options,
                                             providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        outputs = self._session.get_outputs()
        self._output = next((o.name for o in outputs if o.shape and o.shape[-1] == EMBEDDING_DIMENSIONS),
                            outputs[1].name)

    def embed(self, waveform):
        import numpy as np
        emb = self._session.run([self._output], {self._input: waveform})[0]
        return np.mean(emb, axis=0).astype(np.float32)


class TensorFlowYamnetEngine:
    name = "TensorFlow"

    def __init__(self, model_id: str):
        self.model_id = model_id
        self._model = None

    def load(self) -> None:
        import kagglehub
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        self._model = tf.saved_model.load(kagglehub.model_download(self.model_id))

    def embed(self, waveform):
        import numpy as np
        out = self._model(waveform)
        emb = out["embeddings"] if isinstance(out, dict) else out[1]
        return np.mean(emb.numpy(), axis=0).astype(np.float32)


def select_engine(preference: str, model_id: str, reserve_memory: bool = True):
    """Returns an (unloaded) engine for the preference ('auto' | 'onnx' | 'tensorflow')."""
    onnx_path = find_onnx_model()
    onnx_ok = onnx_path is not None and module_available("onnxruntime")
    if onnx_ok:
        source = read_onnx_metadata(onnx_path).get("source_model_id", model_id)
        if source != model_id:
            onnx_ok = False
    if preference in ("auto", "onnx") and onnx_ok:
        return OnnxYamnetEngine(onnx_path, reserve_memory)
    if preference == "onnx":
        if onnx_path is None:
            raise RuntimeError("The ONNX model 'assets/yamnet.onnx' was not found.\n"
                               "Run build.py to create it, or choose the TensorFlow inference engine.")
        if not module_available("onnxruntime"):
            raise RuntimeError("The 'onnxruntime' package is not installed.")
        raise RuntimeError(f"The ONNX model was converted from a different model than '{model_id}'.\n"
                           "Choose the TensorFlow inference engine or restore the default model ID.")
    if not module_available("tensorflow"):
        raise RuntimeError("No inference engine is available:\n"
                           "the ONNX model is missing and TensorFlow is not installed.")
    return TensorFlowYamnetEngine(model_id)


class InferenceService:
    """Process-wide owner of the YAMNet model. All calls run in one persistent thread."""
    _lock = threading.Lock()
    _executor: ThreadPoolExecutor | None = None
    _engine = None
    _key: tuple | None = None

    @classmethod
    def _get_executor(cls) -> ThreadPoolExecutor:
        if cls._executor is None:
            cls._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yamnet-inference")
        return cls._executor

    @classmethod
    def acquire(cls, preference: str, model_id: str, reserve_memory: bool = True) -> "InferenceService":
        """Loads the model once (or again only if the engine/model/options changed) and returns the service."""
        with cls._lock:
            engine = select_engine(preference, model_id, reserve_memory)
            key = (type(engine).__name__, model_id, str(getattr(engine, "model_path", "")),
                   getattr(engine, "reserve_memory", None))
            if cls._key != key:
                cls._get_executor().submit(engine.load).result()
                cls._engine, cls._key = engine, key
            return cls()

    @classmethod
    def is_loaded(cls) -> bool:
        return cls._engine is not None

    @property
    def engine_name(self) -> str:
        return getattr(type(self)._engine, "name", "?")

    def load(self) -> None:  # Embedder protocol compatibility (already loaded by acquire()).
        pass

    def embed(self, waveform):
        return self._get_executor().submit(type(self)._engine.embed, waveform).result()
