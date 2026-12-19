"""
build.py - One-click builder for Audio Similarity Grouper
=========================================================

Just run:   python build.py

What it does (no Python knowledge required):
  1. Checks the Python version.
  2. Prepares uv (downloads and SHA-256 verifies it on Windows x64 if needed). Dependencies are resolved
     in isolated environments without installing or upgrading packages in your Python installation.
  3. Stages the application sources and resources in the system temporary directory. Uses the icon at
     ICON_PATH, or generates a minimalist fallback .ico before packaging if it does not exist.
  4. Converts the YAMNet model to ONNX and VERIFIES it against TensorFlow if no verified model is available.
     Later builds reuse the previously packaged model, a source model or the temporary model cache.
  5. Runs the automated test suite (pytest).
  6. Compiles the application with PyInstaller (--onedir by default). When the ONNX model is available,
     TensorFlow is NOT bundled by default: the distribution goes from ~1.7 GB / 12,000 files to a few hundred MB.
     If conversion fails, BUNDLE_TENSORFLOW = "auto" allows the TensorFlow fallback.
  7. Runs the built executable in headless self-test mode (decoding, inference, clustering, Qt plugins),
     reports the distribution size and publishes the application to 'dist'.

Compact packaging is the default for Windows x64 onedir builds. Use --no-compact
for the official runtime and conventional scientific packaging.

Build caches and intermediate files are stored in the system temporary directory
(%TEMP%\\AudioSimilarityGrouper on Windows), without creating a .venv in the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import sysconfig
import tempfile
import time
import urllib.request
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

# CONFIGURATION
APP_EXE_NAME = "AudioSimilarityGrouper"
ENTRY_SCRIPT = "src/main.py"
ICON_PATH = "assets/app_icon.ico"
ONNX_MODEL_PATH = "assets/yamnet.onnx"
BUILD_ONEFILE = False
RUN_TESTS_BEFORE_BUILD = True
RUN_SELF_TEST_AFTER_BUILD = True
CONVERT_MODEL_TO_ONNX = True
# "auto" = only if no ONNX model is available; True = always; False = never.
BUNDLE_TENSORFLOW: bool | Literal["auto"] = "auto"

BUILD_PACKAGES = ["pyinstaller>=6.5"]
CONVERSION_PACKAGES = ["tensorflow>=2.15", "kagglehub>=0.2", "tf2onnx>=1.16", "onnx>=1.14", "onnxruntime>=1.17"]
TEST_PACKAGES = ["pytest>=8.0", "pytest-qt>=4.4", "librosa>=0.11,<0.12"]
EXCLUDED_MODULES = [
    "librosa", "numba", "llvmlite", "audioread", "pooch", "resampy",
    "tf2onnx", "onnx", "matplotlib", "pandas", "IPython", "jupyter", "notebook", "tkinter",
    "pytest", "_pytest", "pytestqt", "pytest_cov", "coverage", "pyflakes", "torch", "torchvision", "torchaudio", "jax", "jaxlib",
    "cv2", "sympy", "PIL", "PyQt5", "PyQt6", "PySide2",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtWebChannel",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQml",
    "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs",
    "PySide6.QtPdf", "PySide6.QtBluetooth", "PySide6.QtSql", "PySide6.QtDesigner", "PySide6.QtLocation",
]
TENSORFLOW_MODULES = ["tensorflow", "tensorboard", "keras", "tf_keras", "tensorflow_hub", "kagglehub", "h5py",
                      "grpc", "ml_dtypes", "opt_einsum", "flatbuffers"]
METADATA_PACKAGES = ["PySide6-Essentials", "numpy", "scikit-learn", "soundfile", "soxr", "onnxruntime", "blake3", "xxhash"]
PRUNE_UNUSED_QT_FILES = True
PRUNE_QT_PATTERNS = [
    "plugins/platforminputcontexts/*virtualkeyboard*", "plugins/imageformats/*qpdf*", "translations",
    "*Qt6VirtualKeyboard*", "*Qt6Quick*", "*Qt6Qml*", "*Qt6Pdf*", "opengl32sw.dll",
]

ROOT = Path(__file__).resolve().parent
TOTAL_STEPS = 7
UV_VERSION = "0.10.0"
UV_ARCHIVE_URL = (f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/"
                  "uv-x86_64-pc-windows-msvc.zip")
UV_ARCHIVE_SHA256 = "4037b444541f695cd2eb93188a9346de3e334af562381411deade0a31c7bf898"
UV_DOWNLOAD_TIMEOUT = 60
MODEL_METADATA = "yamnet.onnx.json"


def banner(step: int | None, text: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {'Step ' + str(step) + '/' + str(TOTAL_STEPS) + ' - ' if step else ''}{text}")
    print("=" * 78, flush=True)


def run(cmd, *, cwd=ROOT, env=None, **kwargs) -> int:
    args = [str(c) for c in cmd]
    print("  > " + subprocess.list2cmdline(args), flush=True)
    return subprocess.call(args, cwd=str(cwd), env=env, **kwargs)


def checked_run(cmd, **kwargs) -> None:
    code = run(cmd, **kwargs)
    if code:
        raise subprocess.CalledProcessError(code, [str(c) for c in cmd])


def ask_yes_no(question: str) -> bool:
    try:
        return input(f"  {question} [y/N]: ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def format_size(num_bytes: int) -> str:
    return f"{num_bytes / 1024 ** 2:,.1f} MiB"


def temporary_build_cache_directory() -> Path:
    return Path(tempfile.gettempdir()) / APP_EXE_NAME


def windows_extended_path(path: str) -> str:
    """Use Win32 extended-length syntax for an already absolute, normalized path."""
    if path.startswith(("\\\\?\\", "\\\\.\\")):
        return path
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path[2:]
    return "\\\\?\\" + path


@contextmanager
def temporary_build_workspace(cache_root: Path):
    """Clean up long Windows paths without passing extended paths to build tools."""
    root = cache_root.absolute()
    cleanup_root = windows_extended_path(str(root)) if os.name == "nt" else str(root)
    # TemporaryDirectory retains the extended path for recursive removal. The
    # build tools still receive the ordinary path to the same directory.
    temporary = tempfile.TemporaryDirectory(prefix="asg-build-", dir=cleanup_root)
    work = root / Path(temporary.name).name
    try:
        yield work
    finally:
        try:
            temporary.cleanup()
        except OSError as exc:
            # Cleanup is not a build validation step. Preserve both a valid
            # published distribution and any original build/test exception.
            print(f"  [WARN] Could not remove temporary build workspace {work}: {exc}", flush=True)


def uv_cache_directory(cache_root: Path) -> Path:
    return cache_root / "uv" / UV_VERSION


def build_environment(cache_root: Path, work: Path) -> dict[str, str]:
    """Use explicit per-process cache paths; never change the user's environment."""
    env = dict(os.environ)
    locations = {
        "UV_CACHE_DIR": cache_root / "uv" / "cache",
        "PYINSTALLER_CONFIG_DIR": cache_root / "pyinstaller",
        "KAGGLEHUB_CACHE": cache_root / "kagglehub",
        "KERAS_HOME": cache_root / "keras",
        "NUMBA_CACHE_DIR": cache_root / "numba",
        "LIBROSA_CACHE_DIR": cache_root / "librosa",
        "TFHUB_CACHE_DIR": cache_root / "tfhub",
        "XDG_CACHE_HOME": cache_root / "xdg",
        "MPLCONFIGDIR": cache_root / "matplotlib",
        "PIP_CACHE_DIR": cache_root / "pip",
        "JOBLIB_TEMP_FOLDER": work / "joblib",
        "TEMP": work / "temp", "TMP": work / "temp", "TMPDIR": work / "temp",
    }
    for key, path in locations.items():
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", UV_NO_CONFIG="1", UV_NO_PROGRESS="1")
    # Do not let an activated environment or a caller's Python search path leak
    # into the isolated interpreter. Preserve normal PATH and network settings.
    for key in ("VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONPATH", "PYTHONHOME", "UV_PROJECT_ENVIRONMENT",
                "UV_PYTHON", "UV_NO_CACHE", "UV_PROJECT", "UV_WORKING_DIR", "UV_NO_SYNC", "UV_ACTIVE",
                "UV_PYTHON_PREFERENCE", "UV_MANAGED_PYTHON", "UV_PYTHON_DOWNLOADS"):
        env.pop(key, None)
    return env


def uv_bootstrap_supported() -> bool:
    return os.name == "nt" and sysconfig.get_platform() == "win-amd64"


def ensure_uv(cache_root: Path) -> str:
    installed = shutil.which("uv")
    if installed:
        return installed
    if not uv_bootstrap_supported():
        raise RuntimeError("Automatic uv bootstrap supports Windows x64; install uv for this platform and rerun.")
    cache = uv_cache_directory(cache_root)
    executable = cache / "uv.exe"
    if executable.is_file():
        return str(executable)
    cache.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading verified uv {UV_VERSION} for Windows x64...", flush=True)
    with tempfile.TemporaryDirectory(prefix="download-", dir=cache) as directory:
        staging = Path(directory)
        archive = staging / "uv.zip"
        digest = hashlib.sha256()
        with urllib.request.urlopen(UV_ARCHIVE_URL, timeout=UV_DOWNLOAD_TIMEOUT) as response, archive.open("xb") as output:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != UV_ARCHIVE_SHA256:
            raise RuntimeError("uv archive SHA-256 verification failed.")
        candidate = staging / "uv.exe"
        with zipfile.ZipFile(archive) as source:
            members = [info for info in source.infolist()
                       if not info.is_dir() and info.filename.rsplit("/", 1)[-1] == "uv.exe"]
            if len(members) != 1:
                raise RuntimeError("The verified uv archive does not contain exactly one uv.exe.")
            with source.open(members[0]) as input_file, candidate.open("xb") as output:
                shutil.copyfileobj(input_file, output, length=1024 * 1024)
        try:
            os.replace(candidate, executable)
        except PermissionError:
            if not executable.is_file():
                raise
    return str(executable)


def uv_command(uv: str, interpreter: str, requirements: Path | None, packages, command, cache: Path) -> list[str]:
    """Resolve compatible packages in an isolated environment, with no project venv or downloaded Python."""
    args = [uv, "run", "--no-project", "--isolated", "--no-config", "--no-python-downloads",
            "--cache-dir", str(cache), "--python", interpreter]
    if requirements is not None:
        args += ["--with-requirements", str(requirements)]
    for package in packages:
        args += ["--with", package]
    return args + ["--", *map(str, command)]


def check_python() -> None:
    banner(1, "Checking Python")
    print(f"  Python {sys.version.split()[0]} ({struct.calcsize('P') * 8}-bit) at {sys.executable}")
    if sys.version_info < (3, 10):
        raise SystemExit("  [ERROR] Python 3.10 or newer is required.")
    if struct.calcsize("P") != 8:
        print("  [WARN] A 64-bit Python interpreter is recommended; some dependencies may be unavailable.")
    if sys.version_info >= (3, 14):
        print("  [WARN] Some dependencies may not yet publish compatible wheels; Python 3.11 or 3.12 is recommended.")


def stage_project(root: Path, stage: Path) -> None:
    """Build and test a private copy; no bytecode, spec or test data in the checkout."""
    stage.mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "*.onnx.partial")
    for name in ("src", "tests", "tools", "assets"):
        shutil.copytree(root / name, stage / name, ignore=ignore)
    for name in ("build.py", "requirements.txt", "requirements-dev.txt", "pytest.ini"):
        shutil.copy2(root / name, stage / name)


def default_model_id(stage: Path) -> str:
    # Read the source constant without importing Qt or numerical dependencies
    # in the launcher (which has no third-party packages installed).
    import ast
    tree = ast.parse((stage / "src/audio_similarity_grouper/settings.py").read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DEFAULT_YAMNET_MODEL_ID" for t in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise RuntimeError("DEFAULT_YAMNET_MODEL_ID was not found in settings.py.")


def existing_onnx_model(model: Path, model_id: str) -> tuple[Path | None, dict]:
    if not model.is_file() or not model.with_name(MODEL_METADATA).is_file():
        return None, {}
    try:
        meta = json.loads(model.with_name(MODEL_METADATA).read_text(encoding="utf-8"))
        if (isinstance(meta, dict) and meta.get("source_model_id") == model_id and model.stat().st_size > 0
                and 0 <= float(meta["max_rel_diff"]) <= 1e-3 and 0.99999 <= float(meta["min_cosine"]) <= 1.0):
            return model, meta
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None, {}


def model_cache_path(cache_root: Path, converter: Path, model_id: str) -> Path:
    key = hashlib.sha256(converter.read_bytes() + b"\0" + model_id.encode("utf-8")).hexdigest()
    return cache_root / "models" / key / "yamnet.onnx"


def copy_model(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    shutil.copy2(source.with_name(MODEL_METADATA), destination.with_name(MODEL_METADATA))


def cache_model(source: Path, destination: Path, model_id: str) -> None:
    """Publish the pair together, from a staging directory on the same volume."""
    destination.parent.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="model-", dir=destination.parent.parent) as temp:
        candidate = Path(temp) / "verified"
        copy_model(source, candidate / destination.name)
        try:
            candidate.rename(destination.parent)
        except OSError:
            if existing_onnx_model(destination, model_id)[0] is None:
                print(f"  [WARN] Could not publish model cache: {destination.parent}. Using the verified working copy.")


def prepare_onnx_model(stage: Path, cache_root: Path, uv: str, env: dict[str, str], *,
                       model_from: Path | None = None, previous_model: Path | None = None) -> Path | None:
    banner(4, "YAMNet model for ONNX Runtime (converted once, verified against TensorFlow)")
    model_id = default_model_id(stage)
    target = stage / ONNX_MODEL_PATH
    if model_from is not None:
        model, _ = existing_onnx_model(model_from, model_id)
        if model is None:
            raise RuntimeError(f"Requested model or its verification metadata is invalid: {model_from}. "
                               "No replacement model was generated.")
        copy_model(model, target)
        print(f"  [OK] Reusing explicitly selected model: {model} | SHA-256: {file_sha256(target)}")
        return target
    # Preserve the last packaged model byte for byte rather than regenerating
    # it because TEMP has been cleaned. A different model requires an explicit
    # --model-from selection if a valid previous distribution is available.
    if previous_model is not None:
        model, _ = existing_onnx_model(previous_model, model_id)
        if model is not None:
            copy_model(model, target)
            print(f"  [OK] Reusing last packaged model: {model} | SHA-256: {file_sha256(target)}")
            return target
    model, _ = existing_onnx_model(target, model_id)
    if model is not None:
        print(f"  [OK] Reusing the verified source model: {model} | SHA-256: {file_sha256(model)}")
        return model
    converter = stage / "tools/convert_yamnet_to_onnx.py"
    cached = model_cache_path(cache_root, converter, model_id)
    model, _ = existing_onnx_model(cached, model_id)
    if model is not None:
        copy_model(model, target)
        print(f"  [OK] Reusing the verified temporary model: {cached} | SHA-256: {file_sha256(target)}")
        return target
    # Staged copies only: do not touch the user's original model or metadata.
    target.unlink(missing_ok=True)
    target.with_name(MODEL_METADATA).unlink(missing_ok=True)
    if not CONVERT_MODEL_TO_ONNX:
        return None
    command = uv_command(uv, sys.executable, None, CONVERSION_PACKAGES,
                         ["python", "-B", converter, "--model-id", model_id, "--output", target],
                         cache_root / "uv/cache")
    started = time.perf_counter()
    code = run(command, cwd=stage, env=env)
    model, _ = existing_onnx_model(target, model_id)
    if code or model is None:
        target.unlink(missing_ok=True)
        target.with_name(MODEL_METADATA).unlink(missing_ok=True)
        target.with_suffix(".onnx.partial").unlink(missing_ok=True)
        print("  [WARN] ONNX conversion did not pass verification. TensorFlow fallback is available with BUNDLE_TENSORFLOW = 'auto' or True.")
        return None
    cache_model(model, cached, model_id)
    print(f"  [OK] Verified ONNX model ready in {time.perf_counter() - started:,.1f} seconds. "
          f"SHA-256: {file_sha256(model)}")
    return model


def should_bundle_tensorflow(onnx_model: Path | None, policy: bool | Literal["auto"]) -> bool:
    """Resolve the configurable policy, including the original automatic fallback."""
    if isinstance(policy, bool):
        if not policy and onnx_model is None:
            raise RuntimeError("BUNDLE_TENSORFLOW = False but no verified ONNX model is available.")
        return policy
    return onnx_model is None


# Fallback icon (same equalizer design as the previous builder).
def _png_bytes(size: int) -> bytes:
    radius, margin = size * 0.2, size * 0.04
    heights = (0.35, 0.6, 0.85, 0.5, 0.7)
    bar_w, gap = size * 0.11, size * 0.045
    x0 = (size - (len(heights) * bar_w + (len(heights) - 1) * gap)) / 2
    bars = [(x0 + i * (bar_w + gap), size * 0.81 - size * 0.62 * h,
             x0 + i * (bar_w + gap) + bar_w, size * 0.81) for i, h in enumerate(heights)]

    def inside(px, py, left, top, right, bottom, r):
        if px < left or px > right or py < top or py > bottom:
            return False
        cx, cy = min(max(px, left + r), right - r), min(max(py, top + r), bottom - r)
        return (px - cx) ** 2 + (py - cy) ** 2 <= r * r

    raw = bytearray()
    for y in range(size):
        raw.append(0)
        for x in range(size):
            if not inside(x, y, margin, margin, size - margin, size - margin, radius):
                raw += b"\x00\x00\x00\x00"
                continue
            t = (x + y) / (2 * size)
            r, g, b = int(0x2b + (0x7b - 0x2b) * t), int(0x7f + (0x3f - 0x7f) * t), 0xd4
            if any(inside(x, y, *bar, bar_w * 0.35) for bar in bars):
                r = g = b = 255
            raw += bytes((r, g, b, 255))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")


def generate_fallback_icon(path: Path, sizes=(16, 24, 32, 48, 64, 128, 256)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [_png_bytes(s) for s in sizes]
    offset = 6 + 16 * len(images)
    entries = b""
    for s, data in zip(sizes, images):
        dim = 0 if s >= 256 else s
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    path.write_bytes(struct.pack("<HHH", 0, 1, len(images)) + entries + b"".join(images))
    return path


def ensure_icon() -> Path:
    icon = ROOT / ICON_PATH
    if not icon.is_file():
        generate_fallback_icon(icon)
    return icon


def run_tests(*, scientific_overlay: Path | None = None) -> None:
    banner(5, "Running automated tests (pytest)")
    if not RUN_TESTS_BEFORE_BUILD:
        print("  [SKIP] RUN_TESTS_BEFORE_BUILD = False")
        return
    env = scientific_environment(scientific_overlay, dict(os.environ, QT_QPA_PLATFORM="offscreen"))
    if run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], env=env):
        if not ask_yes_no("Build anyway?"):
            raise RuntimeError("Build stopped after failing tests.")
        print("  [WARN] Continuing despite the failed tests.")


def build(icon: Path, onnx_model: Path | None, *, scientific_excludes=(),
          scientific_overlay: Path | None = None, compact_science=False) -> Path:
    bundle_tf = should_bundle_tensorflow(onnx_model, BUNDLE_TENSORFLOW)
    banner(6, f"Compiling with PyInstaller ({'--onefile' if BUILD_ONEFILE else '--onedir'}, "
              f"{'WITH TensorFlow' if bundle_tf else 'ONNX Runtime, without TensorFlow'})")
    cmd = [sys.executable, "-B", "-m", "PyInstaller", "--noconfirm", "--windowed", "--noupx",
           "--name", APP_EXE_NAME, "--icon", str(icon), "--onefile" if BUILD_ONEFILE else "--onedir",
           "--paths", str(ROOT / "src"), "--distpath", str(ROOT / "dist"),
           "--workpath", str(ROOT / "build"), "--specpath", str(ROOT / "build"),
           "--add-data", f"{icon}{os.pathsep}assets", "--collect-submodules", "audio_similarity_grouper",
           "--hidden-import", "soxr", "--hidden-import", "soundfile", "--hidden-import", "blake3", "--hidden-import", "xxhash"]
    if scientific_overlay is not None:
        cmd += ["--paths", str(scientific_overlay)]
    if os.name == "nt" and not BUILD_ONEFILE:
        cmd += ["--runtime-hook", str(ROOT / "tools/pyinstaller_dll_paths.py")]
    if onnx_model is not None:
        cmd += ["--add-data", f"{onnx_model}{os.pathsep}assets",
                "--add-data", f"{onnx_model.with_name(MODEL_METADATA)}{os.pathsep}assets"]
    import importlib.util
    if importlib.util.find_spec("_soundfile_data") is not None:
        cmd += ["--collect-binaries", "_soundfile_data", "--collect-data", "_soundfile_data"]
    for dist in METADATA_PACKAGES:
        cmd += ["--copy-metadata", dist]
    excluded = list(EXCLUDED_MODULES) + list(scientific_excludes)
    if bundle_tf:
        cmd += ["--hidden-import", "tensorflow", "--hidden-import", "kagglehub", "--collect-all", "kagglehub", "--collect-data", "tensorflow"]
    else:
        excluded += TENSORFLOW_MODULES
    for module in excluded:
        cmd += ["--exclude-module", module]
    checked_run(cmd + [str(ROOT / ENTRY_SCRIPT)], env=scientific_environment(scientific_overlay, dict(os.environ)))
    exe = built_executable(ROOT)
    if not exe.is_file():
        raise RuntimeError(f"Expected executable not found: {exe}")
    if onnx_model is not None and not BUILD_ONEFILE:
        verify_packaged_model(onnx_model, exe.parent / "_internal" / ONNX_MODEL_PATH)
    if os.name == "nt" and not BUILD_ONEFILE:
        prune_windows_native_files(exe.parent, scientific_excludes=scientific_excludes, compact=compact_science)
    else:
        prune_unused_qt_files(exe)
    if not BUILD_ONEFILE:
        prune_scientific_build_data(exe.parent)
        if compact_science:
            prune_build_metadata(exe.parent)
    return exe


def built_executable(root: Path) -> Path:
    name = APP_EXE_NAME + (".exe" if os.name == "nt" else "")
    return root / "dist" / name if BUILD_ONEFILE else root / "dist" / APP_EXE_NAME / name


def folder_stats(folder: Path) -> tuple[int, int, int]:
    size = files = folders = 0
    for p in folder.rglob("*"):
        if p.is_symlink():
            continue
        if p.is_dir():
            folders += 1
        elif p.is_file():
            files += 1
            size += p.stat().st_size
    return size, files, folders


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_packaged_model(source: Path, packaged: Path) -> None:
    for original, bundled in ((source, packaged),
                              (source.with_name(MODEL_METADATA), packaged.with_name(MODEL_METADATA))):
        if not bundled.is_file() or file_sha256(original) != file_sha256(bundled):
            raise RuntimeError(f"Packaged model or metadata differs from the selected verified asset: {bundled}")
    print(f"  [MODEL] Packaged ONNX SHA-256: {file_sha256(packaged)}")


def windows_qt_candidate(path: Path, *, compact=False) -> bool:
    """Recognize optional Qt DLLs at either PyInstaller layout, not just PySide6."""
    parts = tuple(part.lower() for part in path.parts)
    name = path.name.lower()
    if path.suffix.lower() != ".dll":
        return False
    if len(parts) == 1 or "pyside6" in parts:
        if name.startswith(("qt6qml", "qt6quick", "qt6virtualkeyboard", "qt6pdf")):
            return True
        if name == "opengl32sw.dll":
            return True
    if "pyside6" in parts and "plugins" in parts:
        return (("platforminputcontexts" in parts and "virtualkeyboard" in name)
                or ("imageformats" in parts and name in (
                    {"qpdf.dll", "qicns.dll", "qtga.dll", "qwbmp.dll"} if compact else {"qpdf.dll"})))
    return False


def native_imports(path: Path) -> set[str]:
    """Inspect normal and delay-load PE imports; fail closed on invalid binaries."""
    import pefile  # A Windows dependency of PyInstaller, used only at build time.

    pe = pefile.PE(str(path), fast_load=True)
    try:
        pe.parse_data_directories(directories=[
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
            pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"],
        ])
        return {entry.dll.decode("ascii").lower()
                for attr in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT")
                for entry in getattr(pe, attr, ())}
    finally:
        pe.close()


def required_qt_candidates(binaries: set[Path], candidates: set[Path], imports: dict[Path, set[str]]) -> set[Path]:
    by_name = {}
    for path in candidates:
        by_name.setdefault(path.name.lower(), set()).add(path)
    pending = list(binaries - candidates)
    required = set()
    while pending:
        for name in imports[pending.pop()]:
            for dependency in by_name.get(name, ()):
                if dependency not in required:
                    required.add(dependency)
                    pending.append(dependency)
    return required


def duplicate_blas_dlls(internal: Path, retained: set[Path], imports: dict[Path, set[str]]) -> set[Path]:
    """Keep the original wheel-local DLLs and drop only byte-identical root copies.

    NumPy and SciPy have their own distinct BLAS libraries; never conflate them.
    Preserve root copies referenced by any consumer outside those two packages.
    The frozen runtime hook registers both wheel-local DLL directories.
    """
    roots = {path.name.lower(): path for path in retained if path.parent == internal
             and path.suffix.lower() == ".dll"}
    wheel_copies = {}
    for local in retained:
        if local.parent not in (internal / "numpy.libs", internal / "scipy.libs") or local.suffix.lower() != ".dll":
            continue
        name = local.name.lower()
        if name.startswith(("libscipy_openblas", "msvcp140-")):
            wheel_copies.setdefault(name, []).append(local)
    duplicates = set()
    for name, copies in wheel_copies.items():
        root = roots.get(name)
        if root is None or any(root.stat().st_size != local.stat().st_size for local in copies):
            continue
        digest = file_sha256(root)
        if all(digest == file_sha256(local) for local in copies):
            duplicates.add(root)
    # Iterate because a retained root DLL may depend on another root duplicate.
    while duplicates:
        outside_imports = set()
        for path in retained - duplicates:
            relative = path.relative_to(internal) if path.is_relative_to(internal) else None
            if relative is not None and relative.parts[0].lower() in {"numpy", "numpy.libs", "scipy", "scipy.libs"}:
                continue
            outside_imports.update(imports[path])
        needed = {path for path in duplicates if path.name.lower() in outside_imports}
        if not needed:
            break
        duplicates.difference_update(needed)
    return duplicates


def scientific_native_candidate(path: Path, exclusions) -> bool:
    if path.suffix.lower() != ".pyd" or len(path.parts) < 2:
        return False
    if path.parts[0] not in {"numpy", "scipy", "sklearn"}:
        return False
    module = ".".join((*path.parts[:-1], path.name.split(".", 1)[0]))
    return any(module == name or module.startswith(name + ".") for name in exclusions)


NATIVE_ALIAS_MANIFEST = "asg-native-aliases.json"


def msvc_alias_candidates(internal: Path, retained: set[Path], imports: dict[Path, set[str]]) -> dict[Path, Path]:
    """Use a wheel-local, identical MSVC alias if no early PE needs the root copy.

    The runtime hook preloads these exact aliases by absolute path before any
    third-party extension is imported. Root/bootloader dependencies (including
    their transitive imports) must still resolve without the runtime hook.
    """
    canonical = internal / "msvcp140.dll"
    if canonical not in retained:
        return {}
    digest = file_sha256(canonical)
    by_name = {}
    for path in retained:
        by_name.setdefault(path.name.lower(), set()).add(path)
    result = {}
    for root in retained:
        if root.parent != internal or not root.name.lower().startswith("msvcp140-") or root.suffix.lower() != ".dll":
            continue
        copies = by_name[root.name.lower()] - {root}
        local = [path for path in copies if path.parent in (internal / "numpy.libs", internal / "scipy.libs")]
        if len(local) != 1 or len(copies) != 1 or file_sha256(root) != digest or file_sha256(local[0]) != digest:
            continue
        # Any root binary might be loaded by the bootloader before our hook.
        early = {p for p in retained if p.parent in (internal, internal.parent)} - {root}
        pending = list(early)
        while pending:
            for name in imports[pending.pop()]:
                for dependency in by_name.get(name, ()):
                    if dependency not in early:
                        early.add(dependency)
                        pending.append(dependency)
        if root not in early:
            result[root] = local[0]
        else:
            consumers = sorted(str(path.relative_to(internal.parent)) for path in early
                               if root.name.lower() in imports[path] and path != root)
            print(f"  [KEEP] Root MSVC alias {root.name} needed before runtime hook: {', '.join(consumers)}", flush=True)
    return result


def prune_windows_native_files(bundle: Path, *, scientific_excludes=(), compact=False) -> None:
    """Remove verified unused Qt/scientific binaries and redundant wheel DLLs."""
    internal = bundle / "_internal"
    if not internal.is_dir():
        print(f"  [WARN] Native DLL pruning skipped: dependency directory not found: {internal}")
        return
    files = [p for p in internal.rglob("*") if p.is_file()]
    binaries = {p for p in files if p.suffix.lower() in {".dll", ".pyd", ".exe"}}
    binaries.update(p for p in bundle.glob("*.exe") if p.is_file())
    candidates = {p for p in binaries if p.is_relative_to(internal)
                  and PRUNE_UNUSED_QT_FILES and windows_qt_candidate(p.relative_to(internal), compact=compact)}
    scientific = {p for p in binaries if p.is_relative_to(internal)
                  and scientific_native_candidate(p.relative_to(internal), scientific_excludes)}
    candidates |= scientific
    # Inspect before deleting anything. Include the EXE and delay-load imports.
    try:
        imports = {p: native_imports(p) for p in binaries}
        required = required_qt_candidates(binaries, candidates, imports)
        retained = binaries - (candidates - required)
        duplicates = duplicate_blas_dlls(internal, retained, imports)
        aliases = msvc_alias_candidates(internal, retained - duplicates, imports) if compact else {}
    except Exception as exc:  # Optional optimization; keep every file if inspection is inconclusive.
        print(f"  [WARN] Native DLL pruning skipped: {type(exc).__name__}: {exc}")
        return
    translations = {p for p in files if PRUNE_UNUSED_QT_FILES and p.suffix.lower() == ".qm"
                    and p.is_relative_to(internal / "PySide6" / "translations")}
    # Store only aliases actually removed by the new cross-package optimization.
    # The ordinary BLAS deduplication retains its existing safety checks.
    if aliases:
        manifest = internal / NATIVE_ALIAS_MANIFEST
        manifest.write_text(json.dumps(sorted(path.relative_to(internal).as_posix() for path in aliases.values())),
                            encoding="utf-8")
    removed = (candidates - required) | duplicates | set(aliases) | translations
    scientific_removed = scientific & removed
    if compact:
        print(f"  [SCIENCE NATIVE] Removed {len(scientific_removed)} validated native extensions after PyInstaller "
              f"({format_size(sum(p.stat().st_size for p in scientific_removed))}).", flush=True)
    for root, local in sorted(aliases.items()):
        print(f"  [NATIVE ALIAS] Retaining {local.relative_to(internal)} instead of redundant root {root.name}", flush=True)
    freed = sum(p.stat().st_size for p in removed)
    for path in sorted(removed):
        print(f"  [PRUNE] {path.relative_to(bundle)} ({format_size(path.stat().st_size)})")
        path.unlink()
    for path in sorted(required):
        print(f"  [KEEP] Optional binary referenced by a retained PE: {path.relative_to(bundle)}")
    qt = internal / "PySide6"
    if qt.is_dir():
        for path in sorted((p for p in qt.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            if not path.is_symlink() and not any(path.iterdir()):
                path.rmdir()
    print(f"  [OK] Removed {len(removed):,} optional/duplicate files ({format_size(freed)}).")


def prune_scientific_build_data(bundle: Path) -> None:
    """Remove explicitly identified build files and unused example/test data.

    PyInstaller hooks may collect these as data even when the corresponding
    Python modules are excluded. Never remove executable extensions, shared
    libraries, wheel metadata or license/notice files here.
    """
    internal = bundle / "_internal"
    build_suffixes = {".lib", ".pyx", ".pxd", ".pxi", ".tp", ".h", ".hpp",
                      ".c", ".cpp", ".in", ".pyi"}
    fixture_suffixes = {".csv", ".gz", ".arff", ".rst", ".jpg", ".jpeg", ".png", ".txt"}
    removed, freed = 0, 0
    for package in ("sklearn", "scipy", "numpy"):
        root = internal / package
        if not root.is_dir() or root.is_symlink():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(root)
            parts = tuple(part.lower() for part in relative.parts)
            name = parts[-1]
            # Preserve legal notices, and anything inside a license directory.
            if any(part.startswith(("license", "licence", "copying", "notice", "copyright"))
                   or part == "sboms" for part in parts):
                continue
            source = name == "meson.build" or path.suffix.lower() in build_suffixes
            fixture = (package == "sklearn" and parts[0] == "datasets" and len(parts) >= 3
                       and (parts[1] in {"data", "descr", "images"} or parts[1:3] == ("tests", "data"))
                       and path.suffix.lower() in fixture_suffixes and not name.startswith("readme"))
            if source or fixture:
                size = path.stat().st_size
                path.unlink()
                removed += 1
                freed += size
                print(f"  [PRUNE DATA] {path.relative_to(bundle)} ({format_size(size)})")
        for path in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if path.is_dir() and not path.is_symlink() and not any(path.iterdir()):
                path.rmdir()
    print(f"  [SCIENCE DATA] Removed {removed:,} build/example/test files ({format_size(freed)}).", flush=True)


def prune_build_metadata(bundle: Path) -> None:
    """Drop build-tool SBOMs and losslessly archive PySide runtime SBOMs.

    Preserve all license/notice files and version metadata. The original
    wheel and its metadata remain unchanged in the temporary uv cache.
    """
    internal = bundle / "_internal"
    removed, freed = 0, 0
    for metadata in internal.glob("pyside6_essentials-*.dist-info"):
        for path in (metadata / "sboms").glob("pyside6-tools-essentials-*"):
            if path.is_file() and not path.is_symlink() and path.name.endswith((".cdx.json", ".spdx", ".spdx.json")):
                freed += path.stat().st_size
                path.unlink()
                removed += 1
    print(f"  [METADATA] Removed {removed} build-tool SBOM files ({format_size(freed)}).", flush=True)
    for metadata in sorted(internal.glob("pyside6_essentials-*.dist-info")):
        archive_runtime_sboms(metadata)


def archive_runtime_sboms(metadata: Path) -> None:
    """Compress only the known runtime SBOM documents in the staged bundle.

    Keep every document byte-for-byte, and retain the original layout inside
    the archive. Never compress license files or Python package metadata.
    Skip the optimization if compression is ineffective or verification fails.
    """
    sboms = metadata / "sboms"
    if metadata.is_symlink() or sboms.is_symlink() or not sboms.is_dir():
        return
    version = metadata.name.removeprefix("pyside6_essentials-").removesuffix(".dist-info")
    paths = [sboms / f"pyside6-essentials-{version}.{suffix}"
             for suffix in ("cdx.json", "spdx", "spdx.json")]
    paths = [path for path in paths if path.is_file() and not path.is_symlink()]
    archive = sboms / "pyside6-runtime-sboms.zip"
    if not paths or archive.exists() or archive.is_symlink():
        return
    try:
        original_size = sum(path.stat().st_size for path in paths)
        with tempfile.TemporaryDirectory(prefix="sboms-", dir=sboms) as work:
            candidate = Path(work) / archive.name
            with zipfile.ZipFile(candidate, "w", compression=zipfile.ZIP_DEFLATED,
                                 compresslevel=9) as output:
                for path in paths:
                    output.write(path, arcname=path.name)
            compressed_size = candidate.stat().st_size
            if compressed_size >= original_size:
                return
            with zipfile.ZipFile(candidate) as output:
                if output.namelist() != [path.name for path in paths] or any(
                        output.read(path.name) != path.read_bytes() for path in paths):
                    raise ValueError("Runtime SBOM archive does not match the source documents.")
            # Publish the verified archive before removing any original document.
            candidate.replace(archive)
        for path in paths:
            path.unlink()
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
        print(f"  [METADATA] Runtime SBOM compression incomplete: {exc}", flush=True)
        return
    print(f"  [METADATA] Archived {len(paths)} runtime SBOM files "
          f"({format_size(original_size)} -> {format_size(compressed_size)}; "
          f"saved {format_size(original_size - compressed_size)}).", flush=True)


def print_dependency_versions() -> None:
    from importlib.metadata import PackageNotFoundError, version

    for name in (*METADATA_PACKAGES, "PySide6", "PySide6-Addons", "shiboken6", "scipy",
                 "PyInstaller", "pyinstaller-hooks-contrib"):
        try:
            print(f"  [VERSION] {name}=={version(name)}")
        except PackageNotFoundError:
            print(f"  [VERSION] {name}: not installed")


def prune_unused_qt_files(exe: Path) -> None:
    if not PRUNE_UNUSED_QT_FILES or BUILD_ONEFILE:
        return
    qt_roots = [p for p in exe.parent.rglob("Qt") if p.is_dir() and p.parent.name == "PySide6"]
    pyside = [p.parent for p in qt_roots] or [p for p in exe.parent.rglob("PySide6") if p.is_dir()]
    removed, freed = [], 0
    for root in {*qt_roots, *pyside}:
        for pattern in PRUNE_QT_PATTERNS:
            for target in list(root.rglob(pattern)) if "/" not in pattern else list(root.glob(pattern)):
                if not target.exists() and not target.is_symlink():
                    continue
                if target.is_dir() and not target.is_symlink():
                    freed += folder_stats(target)[0]
                    shutil.rmtree(target)
                else:
                    freed += 0 if target.is_symlink() else target.stat().st_size
                    target.unlink()
                removed.append(target.relative_to(exe.parent))
    if removed:
        print(f"  [OK] Removed {len(removed):,} unused Qt file(s)/folder(s), {format_size(freed)}.")


def self_test(exe: Path, *, bundle_tf: bool, clustering_reference=None, required=False) -> None:
    banner(7, "Self-test of the built executable (headless)")
    if RUN_SELF_TEST_AFTER_BUILD or required:
        env = dict(os.environ)
        if clustering_reference is not None:
            env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       OPENBLAS_DEFAULT_NUM_THREADS="1", MKL_NUM_THREADS="1")
        if os.name == "nt":
            # Challenge the launcher's policy rather than masking an initialization
            # regression with an already-limited environment in the parent.
            env.update(OPENBLAS_NUM_THREADS="8", OPENBLAS_DEFAULT_NUM_THREADS="8")
        if os.name != "nt" and not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY"):
            env["QT_QPA_PLATFORM"] = "offscreen"
        with tempfile.TemporaryDirectory(prefix="asg-selftest-") as temp:
            report_file = Path(temp) / "report.json"
            code = run([exe, "--self-test", report_file], cwd=exe.parent, env=env, timeout=600)
            if not report_file.is_file():
                raise RuntimeError(f"Executable exited with code {code} without writing a report.")
            report = json.loads(report_file.read_text(encoding="utf-8"))
        for c in report["checks"]:
            print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}")
            detail = c["detail"]
            if isinstance(detail, dict):
                detail = ", ".join(f"{k}: {v}" for k, v in detail.items() if k != "onnx_metadata")
            print(f"         {detail}")
            if not c["ok"] and c.get("traceback"):
                print("         " + c["traceback"].replace("\n", "\n         "))
        print(f"  TensorFlow bundled: {'yes' if report.get('tensorflow_bundled') else 'no'}")
        if not bundle_tf and report.get("tensorflow_bundled"):
            print("  [WARN] TensorFlow was bundled unexpectedly.")
        if code or not report["ok"]:
            raise RuntimeError("Built executable failed its self-test.")
        if clustering_reference is not None:
            actual = next((c["detail"] for c in report["checks"] if c["name"] ==
                           "Clustering (K-Means, Mini-Batch, Silhouette)"), None)
            if actual != clustering_reference:
                raise RuntimeError("Frozen clustering results differ from the unmodified scientific packages.")
            print("  [OK] Frozen scientific results match the reference.")
    else:
        print("  [SKIP] RUN_SELF_TEST_AFTER_BUILD = False")
    size, files, folders = (exe.stat().st_size, 1, 0) if BUILD_ONEFILE else folder_stats(exe.parent)
    print(f"\n  Output size: {format_size(size)} ({files:,} files, {folders:,} folders)")


def scientific_environment(overlay: Path | None, env: dict[str, str]) -> dict[str, str]:
    """Select physical staging copies in child processes, not the global environment."""
    if overlay is None:
        return env
    return dict(env, PYTHONPATH=os.pathsep.join(filter(None, (str(overlay), env.get("PYTHONPATH")))))


def scientific_exclusions() -> tuple[list[str], dict, Path | None]:
    """Compare the original wheels, specialized copies, then blocked imports."""
    from tools.probe_scientific import select_candidates
    from tools.specialize_scientific import create_overlay

    script = ROOT / "tools/probe_scientific.py"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               OPENBLAS_DEFAULT_NUM_THREADS="1", MKL_NUM_THREADS="1")
    overlay = ROOT / "build-scientific"
    with tempfile.TemporaryDirectory(prefix="scientific-") as temp:
        directory = Path(temp)

        def probe(name, candidate_env, exclusions=None):
            output = directory / (name + ".json")
            command = [sys.executable, "-B", script, output]
            if exclusions is not None:
                command += ["--exclude", *exclusions]
            checked_run(command, env=candidate_env)
            return json.loads(output.read_text(encoding="utf-8"))

        reference = probe("baseline", env)
        selected = reference
        selected_overlay = None
        packages = []
        try:
            packages = create_overlay(overlay)
            if packages:
                specialized = probe("specialized", scientific_environment(overlay, env))
                if any(not Path(specialized["origins"][name]).resolve().is_relative_to(overlay.resolve())
                       for name in packages):
                    raise RuntimeError("Scientific probe did not use the staged package copies.")
                if specialized["result"] != reference["result"]:
                    raise RuntimeError("Specialized scientific results differ from the original wheels.")
                selected, selected_overlay = specialized, overlay
                print("  [SCIENCE] Validated private lazy-import copies: " + ", ".join(packages), flush=True)
            else:
                print("  [SCIENCE] No recognized eager-import layout; retaining original wheels.", flush=True)
        except (OSError, ValueError, SyntaxError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"  [WARN] Scientific specialization skipped: {exc}", flush=True)
        candidates = select_candidates(selected["loaded"])
        try:
            comparison = probe("blocked", scientific_environment(selected_overlay, env), candidates)
            if selected_overlay is not None and any(
                    not Path(comparison["origins"][name]).resolve().is_relative_to(overlay.resolve()) for name in packages):
                raise RuntimeError("Blocked scientific probe did not use the staged package copies.")
            if comparison["result"] != reference["result"]:
                raise RuntimeError("Scientific exclusion probe changed the clustering results.")
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
            if selected_overlay is None:
                raise
            # A new library version may need an eagerly imported helper. Keep
            # the original wheels rather than ship a failed specialization.
            print(f"  [WARN] Specialized exclusions rejected; using original wheels: {exc}", flush=True)
            selected_overlay = None
            candidates = select_candidates(reference["loaded"])
            comparison = probe("original-blocked", env, candidates)
            if comparison["result"] != reference["result"]:
                raise RuntimeError("Scientific exclusion probe changed the clustering results.")
    print("  [SCIENCE] Validated optional exclusions: " + ", ".join(candidates), flush=True)
    return candidates, reference["result"], selected_overlay


def bundle_inventory(bundle: Path) -> None:
    """Report actual disk usage; do not make size a publication criterion."""
    groups = {}
    largest = []
    for path in bundle.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(bundle)
        parts = relative.parts
        if len(parts) > 1 and parts[0] == "_internal":
            parts = parts[1:]
        name = parts[0].lower()
        if len(parts) > 1:
            group = name.split(".libs", 1)[0].split("-", 1)[0]
        elif name.startswith(("qt6", "pyside6", "shiboken6")):
            group = "pyside6"
        elif name.startswith("libscipy_openblas"):
            group = "blas (root)"
        else:
            group = "other/root binaries"
        size = path.stat().st_size
        groups[group] = groups.get(group, 0) + size
        largest.append((size, str(relative)))
    print("\n  Deployment inventory (uncompressed):", flush=True)
    for name, size in sorted(groups.items(), key=lambda item: (-item[1], item[0])):
        if size >= 1024**2:
            print(f"    {name:<30} {format_size(size):>12}")
    print("  Largest files:")
    for size, name in sorted(largest, reverse=True)[:15]:
        print(f"    {format_size(size):>12}  {name}")


def compile_stage(*, lean_scientific=False, reduced_onnxruntime=False) -> None:
    if sys.prefix == sys.base_prefix or os.environ.get("ASG_BUILD_STAGE") != str(ROOT):
        raise RuntimeError("Internal compilation stage requires the temporary isolated build workspace.")
    model, _ = existing_onnx_model(ROOT / ONNX_MODEL_PATH, default_model_id(ROOT))
    icon = ensure_icon()
    print_dependency_versions()
    print(f"  [BUILD MODE] ONNX Runtime: {'reduced (verification required)' if reduced_onnxruntime else 'standard / fallback policy'}; "
          f"scientific module exclusions: {'enabled' if lean_scientific else 'disabled'}; "
          f"scientific build-data cleanup: {'disabled (onefile)' if BUILD_ONEFILE else 'enabled'}", flush=True)
    runtime_info = None
    if reduced_onnxruntime:
        from tools import build_reduced_onnxruntime as reduced
        if model is None or BUILD_ONEFILE:
            raise RuntimeError("A reduced runtime requires a verified ONNX model and an onedir build.")
        runtime_info = reduced.load_manifest(ROOT)
        reduced.verify_installed(model, ROOT)
        # The wheel has already passed the official-runtime embedding comparison.
        # Keep it even if a later app test, freezer or distribution step fails.
        cache_root = os.environ.get("ASG_REDUCED_RUNTIME_CACHE")
        if cache_root:
            try:
                reduced.publish_cache(ROOT, Path(cache_root))
                print("  [ORT] Verified wheel cached before application packaging.", flush=True)
            except OSError as exc:
                print(f"  [WARN] Could not cache the verified reduced wheel: {exc}", flush=True)
    exclusions, clustering_reference, overlay = scientific_exclusions() if lean_scientific else ([], None, None)
    if lean_scientific:
        run_tests(scientific_overlay=overlay)
        exe = build(icon, model, scientific_excludes=exclusions, scientific_overlay=overlay, compact_science=True)
    else:
        run_tests()
        exe = build(icon, model)
    if runtime_info is not None:
        reduced.verify_native_files(exe.parent / "_internal", runtime_info)
        print("  [ORT] Packaged reduced runtime binary hashes verified.", flush=True)
    bundle_tf = should_bundle_tensorflow(model, BUNDLE_TENSORFLOW)
    self_test(exe, bundle_tf=bundle_tf, clustering_reference=clustering_reference,
              required=lean_scientific or reduced_onnxruntime)
    if not BUILD_ONEFILE:
        bundle_inventory(exe.parent)


def publish_distribution(stage: Path, root: Path) -> Path:
    """Copy across volumes if necessary, then replace only the build product.

    Keep the previous release intact until the new product has passed validation
    and been copied completely. Intermediate files on the output volume are
    necessary for same-volume rename; they are removed on success/failure.
    """
    source_exe = built_executable(stage)
    source = source_exe if BUILD_ONEFILE else source_exe.parent
    destination_exe = built_executable(root)
    destination = destination_exe if BUILD_ONEFILE else destination_exe.parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".asg-publish-", dir=destination.parent) as temp:
        candidate = Path(temp) / "new"
        if BUILD_ONEFILE:
            shutil.copy2(source, candidate)
        else:
            shutil.copytree(source, candidate, symlinks=True)
        existed = destination.exists() or destination.is_symlink()
        # The rollback copy must not be deleted by TemporaryDirectory if restoring fails.
        backup = destination.parent / f".{destination.name}.previous-{time.time_ns()}"
        if existed:
            destination.rename(backup)
        try:
            candidate.rename(destination)
        except OSError:
            if existed:
                try:
                    backup.rename(destination)
                except OSError:
                    print(f"  [WARN] Previous distribution retained at {backup}", flush=True)
            raise
        if existed:
            try:
                if backup.is_dir() and not backup.is_symlink():
                    shutil.rmtree(backup)
                else:
                    backup.unlink()
            except OSError as exc:
                print(f"  [WARN] Could not remove previous distribution at {backup}: {exc}", flush=True)
    return destination_exe


def run_test_only(uv: str, cache_root: Path, work: Path, env: dict[str, str], coverage: bool,
                  project_root: Path) -> None:
    packages = list(TEST_PACKAGES)
    command = ["python", "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", str(work / "pytest")]
    if coverage:
        packages.append("pytest-cov>=5.0")
        env["COVERAGE_FILE"] = str(work / ".coverage")
        # SonarQube consumes this deliberate output in the checkout.
        command += ["--cov=src", "--cov-branch", "--cov-report=xml:coverage.xml"]
    checked_run(uv_command(uv, sys.executable, project_root / "requirements.txt", packages, command,
                           cache_root / "uv/cache"), cwd=project_root, env=dict(env, QT_QPA_PLATFORM="offscreen"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--test-only", action="store_true", help="Run the test suite without building or converting a model.")
    modes.add_argument("--prepare-model", action="store_true", help="Explicitly export the verified model to assets/ for source execution.")
    modes.add_argument("--run-source", action="store_true", help="Run the application from the checkout using isolated runtime dependencies.")
    modes.add_argument("--_compile", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--coverage", action="store_true", help="Write coverage.xml (requires --test-only).")
    parser.add_argument("--model-from", type=Path, help="Reuse an existing verified yamnet.onnx and its adjacent JSON, byte for byte.")
    compact_mode = parser.add_mutually_exclusive_group()
    compact_mode.add_argument("--compact", action="store_true", help="Use reduced ONNX Runtime and lean scientific packaging (default for Windows x64 onedir).")
    compact_mode.add_argument("--no-compact", action="store_true", help="Use the official ONNX Runtime and conventional scientific packaging.")
    parser.add_argument("--reduced-onnxruntime", action="store_true", help="Build and verify a model-specific ONNX Runtime wheel (Windows x64, experimental).")
    parser.add_argument("--lean-scientific", action="store_true", help="Probe and exclude optional SciPy/scikit-learn modules from the frozen app (experimental).")
    args = parser.parse_args()
    if args.no_compact and (args.reduced_onnxruntime or args.lean_scientific):
        parser.error("--no-compact cannot be combined with individual compact options.")
    distribution = not (args.test_only or args.prepare_model or args.run_source or args._compile)
    default_compact = (distribution and not args.no_compact and not args.reduced_onnxruntime
                       and not args.lean_scientific and uv_bootstrap_supported() and not BUILD_ONEFILE)
    reduce_ort = args.compact or args.reduced_onnxruntime or default_compact
    lean_science = args.compact or args.lean_scientific or default_compact
    if (reduce_ort or lean_science) and (args.test_only or args.prepare_model or args.run_source):
        parser.error("Compact packaging options require a distribution build.")
    if reduce_ort and (not uv_bootstrap_supported() or BUILD_ONEFILE):
        parser.error("Reduced ONNX Runtime requires Windows x64 and an onedir build.")
    if args.coverage and not args.test_only:
        parser.error("--coverage requires --test-only")
    if args.model_from is not None and (args.test_only or args.run_source or args._compile):
        parser.error("--model-from is only available for builds and --prepare-model")
    if args._compile:
        compile_stage(lean_scientific=lean_science, reduced_onnxruntime=reduce_ort)
        return 0
    check_python()
    if distribution and not (reduce_ort or lean_science or args.no_compact):
        print("  [BUILD MODE] Conventional packaging: reduced runtime requires Windows x64 onedir.", flush=True)
    cache_root = temporary_build_cache_directory()
    cache_root.mkdir(parents=True, exist_ok=True)
    banner(2, "Preparing uv and temporary build workspace")
    uv = ensure_uv(cache_root)
    with temporary_build_workspace(cache_root) as work:
        env = build_environment(cache_root, work)
        if args.test_only:
            # Coverage must refer to the real checkout for SonarQube; otherwise
            # test a temporary copy just like the normal build.
            project_root = ROOT if args.coverage else work / "project"
            if not args.coverage:
                stage_project(ROOT, project_root)
            run_test_only(uv, cache_root, work, env, args.coverage, project_root)
            return 0
        if args.run_source:
            model, _ = existing_onnx_model(ROOT / ONNX_MODEL_PATH, default_model_id(ROOT))
            if model is None:
                raise RuntimeError("Run build.py --prepare-model first to export a verified source model.")
            checked_run(uv_command(uv, sys.executable, ROOT / "requirements.txt", [],
                                   ["python", "-B", ROOT / ENTRY_SCRIPT], cache_root / "uv/cache"), env=env)
            return 0
        stage = work / "project"
        stage_project(ROOT, stage)
        banner(3, "Staging application sources and resources")
        previous_model = None if BUILD_ONEFILE else built_executable(ROOT).parent / "_internal" / ONNX_MODEL_PATH
        model = prepare_onnx_model(stage, cache_root, uv, env,
                                   model_from=args.model_from.resolve() if args.model_from is not None else None,
                                   previous_model=previous_model)
        if args.prepare_model:
            if model is None:
                raise RuntimeError("No verified model available for source execution.")
            copy_model(model, ROOT / ONNX_MODEL_PATH)
            print(f"  [OK] Exported verified model to {ROOT / ONNX_MODEL_PATH}")
            return 0
        bundle_tf = should_bundle_tensorflow(model, BUNDLE_TENSORFLOW)
        if (reduce_ort or lean_science) and bundle_tf:
            raise RuntimeError("Compact packaging requires a verified ONNX model without TensorFlow. Use --no-compact for the conventional fallback.")
        packages = list(BUILD_PACKAGES)
        if RUN_TESTS_BEFORE_BUILD:
            packages.extend(TEST_PACKAGES)
        if bundle_tf:
            if model is None:
                print("  [WARN] No verified ONNX model is available; building with TensorFlow instead.")
            packages.extend(["tensorflow>=2.15", "kagglehub>=0.2"])
        compile_command = ["python", "-B", stage / "build.py", "--_compile"]
        if reduce_ort:
            from tools import build_reduced_onnxruntime as reduced
            if bundle_tf or model is None:
                raise RuntimeError("A reduced ONNX Runtime build requires a verified YAMNet ONNX model, without TensorFlow.")
            # Resolve the reference from the normal runtime requirements, not from a fixed ORT version.
            reference_packages = ["onnx", *TEST_PACKAGES] if RUN_TESTS_BEFORE_BUILD else ["onnx"]
            checked_run(uv_command(uv, sys.executable, stage / "requirements.txt", reference_packages,
                                   ["python", "-B", stage / "tools/build_reduced_onnxruntime.py",
                                    "--model", model, "--stage", stage, "--cache", cache_root,
                                    "--uv", uv, "--python", sys.executable, "--uv-cache", cache_root / "uv/cache"],
                                   cache_root / "uv/cache"), cwd=stage, env=env)
            info = reduced.load_manifest(stage)
            # The wheel is a direct requirement. Match the reference NumPy version in this build only.
            packages.extend([str(stage / info["wheel"]), "numpy==" + info["numpy_version"]])
            compile_command.append("--reduced-onnxruntime")
            env["ASG_REDUCED_RUNTIME_CACHE"] = str(cache_root)
        if lean_science:
            compile_command.append("--lean-scientific")
        env["ASG_BUILD_STAGE"] = str(stage.resolve())
        checked_run(uv_command(uv, sys.executable, stage / "requirements.txt", packages,
                               compile_command, cache_root / "uv/cache"), cwd=stage, env=env)
        if not BUILD_ONEFILE:
            previous = built_executable(ROOT)
            if previous.is_file():
                before = folder_stats(previous.parent)[0]
                after = folder_stats(built_executable(stage).parent)[0]
                if before:
                    print(f"  Previous deployment: {format_size(before)} | Candidate: {format_size(after)} | "
                          f"Change: {(after - before) / before * 100:+.1f}%")
        exe = publish_distribution(stage, ROOT)
    banner(None, "BUILD SUCCEEDED")
    print(f"  Executable: {exe}")
    if not BUILD_ONEFILE:
        print(f"  Distribute the whole folder: {exe.parent}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"  [ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
