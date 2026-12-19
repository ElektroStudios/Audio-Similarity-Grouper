"""
Headless self-test of an installation (development tree or frozen PyInstaller build).

    AudioSimilarityGrouper.exe --self-test report.json

Runs every native component the application depends on, without showing any window, and writes a JSON report:
Qt platform/image plugins and the bundled icon, audio decoding (libsndfile + soxr), silence trimming, YAMNet
inference with the engine the application would really use, K-Means/Silhouette, SQLite and process memory.
build.py runs it against the freshly built executable, so a broken build is detected before it is distributed.
Exit code 0 = every check passed.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

from . import APP_TITLE


def run_self_test(report_path: str | None = None) -> int:
    report: dict = {"application": APP_TITLE, "frozen": bool(getattr(sys, "frozen", False)),
                    "python": sys.version.split()[0], "checks": [], "ok": False}

    def check(name: str, fn) -> None:
        started = time.perf_counter()
        try:
            detail = fn()
            report["checks"].append({"name": name, "ok": True, "detail": detail,
                                     "seconds": round(time.perf_counter() - started, 3)})
        except Exception as ex:  # noqa: BLE001 - every failure must be reported, never raised
            report["checks"].append({"name": name, "ok": False, "detail": f"{type(ex).__name__}: {ex}",
                                     "traceback": traceback.format_exc(limit=6)})

    with tempfile.TemporaryDirectory(prefix="asg-selftest-") as tmp:
        tmp_dir = Path(tmp)
        check("Qt platform, style, icons and theme", lambda: _check_qt(tmp_dir))
        check("Main window (built hidden)", lambda: _check_main_window(tmp_dir))
        check("Audio decoding (libsndfile + soxr)", lambda: _check_decoding(tmp_dir))
        check("Silence trimming and preprocessing", _check_preprocessing)
        check("YAMNet inference", _check_inference)
        if sys.platform == "win32":
            check("OpenBLAS startup thread limit", _check_openblas_threads)
        check("Clustering (K-Means, Mini-Batch, Silhouette)", _check_clustering)
        check("SQLite database", lambda: _check_sqlite(tmp_dir))
        check("File content hashes (database keys)", lambda: _check_hashes(tmp_dir))
        check("Process memory", _check_memory)

    import importlib.util
    report["tensorflow_bundled"] = importlib.util.find_spec("tensorflow") is not None
    report["librosa_bundled"] = importlib.util.find_spec("librosa") is not None
    report["ok"] = all(c["ok"] for c in report["checks"])
    text = json.dumps(report, indent=4, default=str)
    if report_path:
        Path(report_path).write_text(text, encoding="utf-8")
    elif sys.stdout is not None:
        print(text)
    return 0 if report["ok"] else 1


def _check_qt(tmp_dir: Path) -> dict:
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QApplication, QStyleFactory

    from .app import load_app_icon, resource_path, ICON_RELATIVE_PATH
    from .gui.icons import ICONS
    from .gui.themes import apply_theme

    app = QApplication.instance() or QApplication([sys.argv[0]])
    icon_file = resource_path(ICON_RELATIVE_PATH)
    icon = load_app_icon()
    if icon.isNull() or icon.pixmap(QSize(32, 32)).isNull():
        raise RuntimeError("The application icon cannot be rendered.")
    if icon_file.is_file() and not icon.availableSizes():
        raise RuntimeError(f"The bundled icon exists but Qt cannot read it (missing 'qico' plugin?): {icon_file}")
    if ICONS.get("analyze").pixmap(28, 28).isNull():
        raise RuntimeError("The toolbar icons cannot be painted.")
    if "Fusion" not in QStyleFactory.keys():
        raise RuntimeError("The 'Fusion' style is not available.")
    apply_theme(app, "Dark")
    apply_theme(app, "Light")
    return {"platform": app.platformName(), "icon_file": str(icon_file) if icon_file.is_file() else None,
            "icon_sizes": [f"{s.width()}x{s.height()}" for s in icon.availableSizes()]}


def _check_main_window(tmp_dir: Path) -> dict:
    """Builds the real main window (never shown) with settings and database inside the temporary folder."""
    from PySide6.QtWidgets import QApplication

    from .gui.main_window import MainWindow
    from .settings import AppSettings

    app = QApplication.instance() or QApplication([sys.argv[0]])
    settings = AppSettings(cache_db_path=str(tmp_dir / "selftest.db"), show_tray_icon=False, theme="Dark")
    window = MainWindow(settings, tmp_dir / "selftest.settings.json")
    try:
        app.processEvents()
        toolbar = [a.text() for a in window.toolbar.actions() if not a.isSeparator()]
        menus = [m.title().replace("&", "") for m in window.menuBar().findChildren(type(window.menu_recent))
                 if m.parent() is window.menuBar()]
        if len(toolbar) < 7 or not menus or window.tabs.count() < 4:
            raise RuntimeError(f"Incomplete window: toolbar {toolbar}, menus {menus}, tabs {window.tabs.count()}")
        return {"title": window.windowTitle(), "tabs": [window.tabs.tabText(i) for i in range(window.tabs.count())],
                "toolbar_buttons": len(toolbar)}
    finally:
        window._force_quit = True
        window.close()
        window.deleteLater()
        app.processEvents()


def _check_decoding(tmp_dir: Path) -> dict:
    import numpy as np
    import soundfile as sf

    from .audio import decode_mono_16k

    t = np.arange(3 * 44100) / 44100
    stereo = np.stack([0.4 * np.sin(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 660 * t)], axis=1)
    wav = tmp_dir / "tone.wav"
    sf.write(wav, stereo.astype(np.float32), 44100, subtype="PCM_16")
    decoded = decode_mono_16k(wav, None)
    if decoded.dtype != np.float32 or decoded.shape != (48000,):
        raise RuntimeError(f"Unexpected decoded signal: {decoded.dtype} {decoded.shape}")
    detail = {"libsndfile": getattr(sf, "__libsndfile_version__", "?"), "wav_samples": int(decoded.size)}
    mp3 = tmp_dir / "tone.mp3"
    try:
        sf.write(mp3, stereo.astype(np.float32), 44100, format="MP3")
    except Exception as ex:  # noqa: BLE001 - libsndfile builds without MP3 encoding are reported, not fatal
        detail["mp3"] = f"not tested (cannot encode MP3 here: {ex})"
    else:
        detail["mp3_samples"] = int(decode_mono_16k(mp3, None).size)
    return detail


def _check_preprocessing() -> dict:
    import numpy as np

    from .audio import preprocess_waveform
    from .cache_db import AudioParams

    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(32000) / 16000)).astype(np.float32)
    padded = np.concatenate([np.zeros(16000, np.float32), tone, np.zeros(16000, np.float32)])
    out = preprocess_waveform(padded, AudioParams("selftest", 180, 40, True))
    if not (tone.size <= out.size < padded.size) or not np.isfinite(out).all():
        raise RuntimeError(f"Trimming produced {out.size} samples from {padded.size}.")
    return {"input_samples": int(padded.size), "trimmed_samples": int(out.size)}


def _check_inference() -> dict:
    import numpy as np

    from .audio import InferenceService, find_onnx_model, read_onnx_metadata
    from .settings import DEFAULT_YAMNET_MODEL_ID

    service = InferenceService.acquire("auto", DEFAULT_YAMNET_MODEL_ID)
    t = np.arange(5 * 16000) / 16000
    emb = service.embed((0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    if emb.shape != (1024,) or not np.isfinite(emb).all() or float(np.linalg.norm(emb)) <= 0:
        raise RuntimeError(f"Invalid embedding: shape {emb.shape}")
    onnx = find_onnx_model()
    return {"engine": service.engine_name, "embedding_norm": round(float(np.linalg.norm(emb)), 4),
            "onnx_model": str(onnx) if onnx else None, "onnx_metadata": read_onnx_metadata(onnx) if onnx else {}}


def _check_clustering() -> dict:
    """Exercise the actual production paths and report a deterministic fingerprint."""
    import hashlib
    import importlib
    import numpy as np
    import sklearn
    from threadpoolctl import threadpool_limits
    from .clustering import (NORMALIZATION_L2, NORMALIZATION_STANDARD, ENGINE_FULL, ENGINE_MINIBATCH,
                             assignment_confidence, evaluate_k_range, fit_kmeans,
                             normalize_feature_matrix, rank_auto_k)

    rng = np.random.default_rng(0)
    # Positive, directionally separated groups exercise both standard and L2 normalization.
    centers = np.full((3, 1024), 0.1, dtype=np.float32)
    for i, indices in enumerate(np.array_split(np.arange(1024), 3)):
        centers[i, indices] = 5.0
    data = np.concatenate([rng.normal(center, 0.05, (40, 1024)) for center in centers]).astype(np.float32)
    digest = hashlib.sha256()
    scores = []
    # Load native modules before limiting threads; otherwise newly loaded OpenMP
    # libraries could run with their default thread count in the reference probe.
    for module in ("sklearn.cluster", "sklearn.metrics", "sklearn.preprocessing"):
        importlib.import_module(module)
    with threadpool_limits(limits=1):
        for method in (NORMALIZATION_L2, NORMALIZATION_STANDARD):
            normalized, _ = normalize_feature_matrix(data, method)
            labels, distances = fit_kmeans(normalized, 3, n_init=3)
            confidence, runner_up = assignment_confidence(distances, labels)
            if (len(set(labels.tolist())) != 3 or not np.isfinite(distances).all()
                    or not np.isfinite(confidence).all() or np.any(runner_up == labels)):
                raise RuntimeError(f"Unexpected grouping result ({method}).")
            for values in (normalized, labels, distances, confidence, runner_up):
                digest.update(np.ascontiguousarray(values).tobytes())
            for engine in (ENGINE_FULL, ENGINE_MINIBATCH):
                for sample in (0, 60):
                    result = evaluate_k_range(normalized, [2, 3, 4], engine=engine,
                                              n_init=3, batch_size=64, sample_size=sample)
                    ranked, elbow = rank_auto_k(result)
                    best = ranked[0]
                    if best.k != 3 or not np.isfinite(best.silhouette) or best.silhouette <= 0:
                        raise RuntimeError(f"Unexpected Auto-K result ({method}, {engine}, sample={sample}).")
                    scores.append(best.silhouette)
                    digest.update(repr((elbow, [(r.k, r.silhouette, r.inertia) for r in ranked])).encode('ascii'))
    return {"scikit_learn": sklearn.__version__, "silhouette": round(min(scores), 4),
            "result_sha256": digest.hexdigest()}


def _check_openblas_threads() -> dict:
    """Check the native thread pools before the deterministic clustering test."""
    from importlib import import_module
    from threadpoolctl import threadpool_info

    from .startup import openblas_thread_limit

    limit = openblas_thread_limit()
    if any(os.environ.get(name) != str(limit) for name in
           ("OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS")):
        raise RuntimeError("The OpenBLAS startup environment was not configured.")
    # Ensure SciPy's own OpenBLAS DLL is loaded as well as NumPy's, before
    # _check_clustering temporarily limits native thread pools.
    import_module("numpy")
    import_module("scipy.linalg")
    pools = [pool for pool in threadpool_info() if pool.get("internal_api") == "openblas"]
    if not pools:
        if getattr(sys, "frozen", False):
            raise RuntimeError("No OpenBLAS runtime detected in the built executable.")
        return {"libraries": 0, "threads": "not applicable (no OpenBLAS runtime detected)"}
    counts = [pool.get("num_threads") for pool in pools]
    # A runtime may choose fewer threads on a restricted CPU affinity mask.
    if any(not isinstance(count, int) or not 1 <= count <= limit for count in counts):
        raise RuntimeError(f"Expected 1 to {limit} threads per OpenBLAS runtime, found {counts}.")
    return {"libraries": len(pools), "thread_limit": limit, "threads": counts}


def _check_sqlite(tmp_dir: Path) -> dict:
    import sqlite3
    conn = sqlite3.connect(tmp_dir / "selftest.db")
    try:
        mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        conn.execute("CREATE TABLE t (k TEXT PRIMARY KEY, v BLOB)")
        conn.execute("INSERT INTO t VALUES (?, ?)", ("key", b"\x00" * 4096))
        conn.commit()
    finally:
        conn.close()
    return {"sqlite": sqlite3.sqlite_version, "journal_mode": mode}


def _check_hashes(tmp_dir: Path) -> dict:
    """Every content-hash key mode against published test vectors for the 9 bytes '123456789'."""
    from .naming import hash_file
    expected = {
        "crc32": "cbf43926",
        "md5": "25f9e794323b453885f5181f1b624d0b",
        "sha256": "15e2b0d3c33891ebb0f1ef609ec419420c20e320ce94c65fbc8c3312448eb225",
        "xxh3_128": None, "blake3": None, "blake2b": None, "sha1": None, "sha512": None,
    }
    sample = tmp_dir / "hash_vector.bin"
    sample.write_bytes(b"123456789")
    detail = {}
    for algorithm, want in expected.items():
        got = hash_file(sample, algorithm)
        if want is not None and got != want:
            raise RuntimeError(f"{algorithm}: {got} (expected {want})")
        detail[algorithm] = got[:16] + ("..." if len(got) > 16 else "")
    return detail


def _check_memory() -> dict:
    from .formatting import format_byte_size
    from .platform_utils import process_memory
    private, working_set = process_memory()
    return {"private_bytes": format_byte_size(private), "working_set": format_byte_size(working_set),
            "pid": os.getpid()}
