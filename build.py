"""
build.py - One-click builder for Audio Similarity Grouper
=========================================================

Just run:   python build.py

What it does (no Python knowledge required):
  1. Checks the Python version.
  2. Installs ONLY the missing dependencies (or the ones outside the supported version ranges). Nothing that is
     already installed and compatible gets upgraded, unless UPGRADE_PACKAGES = True.
  3. Uses the icon at ICON_PATH, or generates a minimalist fallback .ico if it does not exist.
  4. Converts the YAMNet model to ONNX (assets/yamnet.onnx) and VERIFIES it against TensorFlow. This runs once:
     the converted model is reused by later builds. TensorFlow is needed for this step only.
  5. Runs the automated test suite (pytest).
  6. Compiles the application with PyInstaller (--onedir by default). When the ONNX model is available,
     TensorFlow is NOT bundled: the 'dist' folder goes from ~1.7 GB / 12,000 files to a few hundred MB.
  7. Runs the built executable in headless self-test mode (decoding, inference, clustering, Qt plugins) and
     reports the size of the 'dist' folder.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

# ==============================================================================
# CONFIGURATION (edit these values if needed)
# ==============================================================================
APP_EXE_NAME = "AudioSimilarityGrouper"
ENTRY_SCRIPT = "src/main.py"
ICON_PATH = "assets/app_icon.ico"        # Your own .ico; a fallback is generated if missing.
ONNX_MODEL_PATH = "assets/yamnet.onnx"   # Created (and verified) by step 4; reused afterwards.
BUILD_ONEFILE = False                    # False = --onedir (fast startup, recommended); True = single .exe
RUN_TESTS_BEFORE_BUILD = True            # Run pytest before compiling.
RUN_SELF_TEST_AFTER_BUILD = True         # Run the built .exe with --self-test.
CONVERT_MODEL_TO_ONNX = True             # Step 4. False = never convert (TensorFlow will be bundled instead).
BUNDLE_TENSORFLOW = "auto"               # "auto" = only if the ONNX model is not available; True = always; False = never
UPGRADE_PACKAGES = False                 # True = 'pip install --upgrade' within the version ranges below.

# (import name, pip requirement). Ranges are the tested ones.
RUNTIME_PACKAGES = [
    ("PySide6", "PySide6>=6.6"),
    ("numpy", "numpy>=1.26"),
    ("sklearn", "scikit-learn>=1.4"),
    ("soundfile", "soundfile>=0.12"),
    ("soxr", "soxr>=0.3.7"),
    ("onnxruntime", "onnxruntime>=1.17"),
    ("blake3", "blake3>=0.4"),
    ("xxhash", "xxhash>=3.0"),
]
BUILD_PACKAGES = [("PyInstaller", "pyinstaller>=6.5")]
# Only for step 4 (YAMNet -> ONNX). Never bundled when the ONNX model exists.
CONVERSION_PACKAGES = [
    ("tensorflow", "tensorflow>=2.15"),
    ("kagglehub", "kagglehub>=0.2"),
    ("tf2onnx", "tf2onnx>=1.16"),
    ("onnx", "onnx>=1.14"),
]
# Only for step 5. librosa is the REFERENCE the decoder/trimmer are verified against (bit for bit); the
# application itself does not use it. librosa 1.x changed its decoding, so the reference is pinned to 0.11.
TEST_PACKAGES = [
    ("pytest", "pytest>=8.0"),
    ("pytestqt", "pytest-qt>=4.4"),
    ("librosa", "librosa>=0.11,<0.12"),
]

# Never bundled (not used at run time, or only by the build/tests). Keeps 'dist' small and avoids PyInstaller
# aborting when several Qt bindings are installed.
EXCLUDED_MODULES = [
    "librosa", "numba", "llvmlite", "audioread", "pooch", "resampy",
    "tf2onnx", "onnx", "matplotlib", "pandas", "IPython", "jupyter", "notebook", "tkinter",
    "pytest", "_pytest", "pytestqt", "pyflakes", "torch", "torchvision", "torchaudio", "jax", "jaxlib",
    "cv2", "sympy", "PIL", "PyQt5", "PyQt6", "PySide2",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtWebChannel",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQml",
    "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs",
    "PySide6.QtPdf", "PySide6.QtBluetooth", "PySide6.QtSql", "PySide6.QtDesigner", "PySide6.QtLocation",
]
TENSORFLOW_MODULES = ["tensorflow", "tensorboard", "keras", "tf_keras", "tensorflow_hub", "kagglehub", "h5py",
                      "grpc", "ml_dtypes", "opt_einsum", "flatbuffers"]
METADATA_PACKAGES = ["PySide6", "numpy", "scikit-learn", "soundfile", "soxr", "onnxruntime", "blake3", "xxhash"]
# Qt files collected by PyInstaller's PySide6 hooks that a Qt Widgets application never loads: the virtual
# keyboard input method (which drags in Qt Quick + QML), the PDF image reader (Qt PDF), the software OpenGL
# renderer and Qt's own translations (the application installs none). Removed after compiling; the self-test
# (step 7) then proves the executable still works. Set PRUNE_UNUSED_QT_FILES = False to keep them.
PRUNE_UNUSED_QT_FILES = True
PRUNE_QT_PATTERNS = [
    "plugins/platforminputcontexts/*virtualkeyboard*", "plugins/imageformats/*qpdf*", "translations",
    "*Qt6VirtualKeyboard*", "*Qt6Quick*", "*Qt6Qml*", "*Qt6Pdf*", "opengl32sw.dll",
]
# ==============================================================================

ROOT = Path(__file__).resolve().parent
TOTAL_STEPS = 7


def banner(step: int | None, text: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {'Step ' + str(step) + '/' + str(TOTAL_STEPS) + ' - ' if step else ''}{text}")
    print("=" * 78, flush=True)


def run(cmd: list[str], **kwargs) -> int:
    print("  > " + " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    return subprocess.call(cmd, cwd=str(ROOT), **kwargs)


def ask_yes_no(question: str) -> bool:
    try:
        return input(f"  {question} [y/N]: ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def format_size(num_bytes: int) -> str:
    try:
        sys.path.insert(0, str(ROOT / "src"))
        from audio_similarity_grouper.formatting import format_byte_size
        return format_byte_size(num_bytes)
    except Exception:  # noqa: BLE001 - cosmetic only
        return f"{num_bytes / 1024 ** 2:,.1f} MB"


# ------------------------------------------------------------------------------
# Dependency handling (install only what is missing / incompatible)
# ------------------------------------------------------------------------------
def _requirement_tools():
    try:
        from packaging.requirements import Requirement
    except ImportError:  # pragma: no cover - pip always vendors 'packaging'
        from pip._vendor.packaging.requirements import Requirement  # type: ignore
    return Requirement


def package_status(requirement: str) -> tuple[str, str | None]:
    """Returns ('ok' | 'missing' | 'incompatible', installed version)."""
    import importlib.metadata
    req = _requirement_tools()(requirement)
    try:
        version = importlib.metadata.version(req.name)
    except importlib.metadata.PackageNotFoundError:
        return "missing", None
    if req.specifier and not req.specifier.contains(version, prereleases=True):
        return "incompatible", version
    return "ok", version


# Installed packages that optional groups (tests, conversion) must never upgrade or downgrade: they are pinned
# to their installed version in the same pip command, so pip fails cleanly instead of breaking them.
PROTECTED_PACKAGES = ["numpy", "protobuf", "tensorflow"]


def installed_pins(exclude: list[str]) -> list[str]:
    import importlib.metadata
    pins = []
    for name in PROTECTED_PACKAGES:
        if any(_requirement_tools()(r).name.lower() == name for r in exclude):
            continue
        try:
            pins.append(f"{name}=={importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            pass
    return pins


def ensure_packages(packages: list[tuple[str, str]], group: str, required: bool = True,
                    protect_installed: bool = False) -> bool:
    """Installs the packages of a group that are missing or outside their range. Returns True if all usable."""
    to_install = []
    for import_name, requirement in packages:
        status, version = package_status(requirement)
        label = f"{requirement:<26}"
        if status == "ok" and not UPGRADE_PACKAGES:
            print(f"  [OK]      {label} installed: {version}")
            continue
        if status == "incompatible":
            print(f"  [UPDATE]  {label} installed: {version} (outside the supported range)")
        elif status == "missing":
            print(f"  [INSTALL] {label} not installed")
        else:
            print(f"  [UPGRADE] {label} installed: {version}")
        to_install.append(requirement)
    if to_install:
        pins = installed_pins(to_install) if protect_installed else []
        if pins:
            print(f"  Keeping the installed versions of: {', '.join(pins)}")
        cmd = [sys.executable, "-m", "pip", "install"] + (["--upgrade"] if UPGRADE_PACKAGES else []) + \
            to_install + pins
        if run(cmd) != 0:
            message = f"Installing the {group} packages failed: {', '.join(to_install)}"
            if required:
                raise SystemExit(f"  [ERROR] {message}. Read the messages above.")
            print(f"  [WARN] {message}.")
    import importlib
    importlib.invalidate_caches()
    unusable = []
    for import_name, requirement in packages:
        try:
            __import__(import_name)
        except Exception as ex:  # noqa: BLE001 - any import failure means the package is unusable
            unusable.append(f"{requirement} ({type(ex).__name__}: {ex})")
    if unusable:
        message = "These packages cannot be imported:\n    " + "\n    ".join(unusable)
        if required:
            raise SystemExit(f"  [ERROR] {message}")
        print(f"  [WARN] {message}")
        return False
    return True


# ------------------------------------------------------------------------------
# Fallback icon generator (pure Python: no third-party packages required)
# ------------------------------------------------------------------------------
def _png_bytes(size: int) -> bytes:
    """Renders a minimalist rounded-square equalizer icon as RGBA PNG bytes."""
    radius = size * 0.2
    margin = size * 0.04
    heights = (0.35, 0.6, 0.85, 0.5, 0.7)
    bar_w = size * 0.11
    gap = size * 0.045
    x0 = (size - (len(heights) * bar_w + (len(heights) - 1) * gap)) / 2
    bars = []
    for i, h in enumerate(heights):
        bx = x0 + i * (bar_w + gap)
        bh = size * 0.62 * h
        bars.append((bx, size * 0.81 - bh, bx + bar_w, size * 0.81))

    def inside_round_rect(px, py, left, top, right, bottom, r):
        if px < left or px > right or py < top or py > bottom:
            return False
        cx = min(max(px, left + r), right - r)
        cy = min(max(py, top + r), bottom - r)
        return (px - cx) ** 2 + (py - cy) ** 2 <= r * r

    raw = bytearray()
    for y in range(size):
        raw.append(0)  # PNG filter type 0
        for x in range(size):
            px, py = x + 0.5, y + 0.5
            if not inside_round_rect(px, py, margin, margin, size - margin, size - margin, radius):
                raw += b"\x00\x00\x00\x00"
                continue
            t = (px + py) / (2 * size)
            r = int(0x2b + (0x7b - 0x2b) * t)
            g = int(0x7f + (0x3f - 0x7f) * t)
            b = 0xd4
            for (left, top, right, bottom) in bars:
                if inside_round_rect(px, py, left, top, right, bottom, bar_w * 0.35):
                    r, g, b = 255, 255, 255
                    break
            raw += bytes((r, g, b, 255))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")


def generate_fallback_icon(path: Path, sizes=(16, 24, 32, 48, 64, 128, 256)) -> Path:
    """Writes a multi-resolution PNG-compressed .ico file (supported by Windows Vista+)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [_png_bytes(s) for s in sizes]
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries = b""
    for s, data in zip(sizes, images):
        dim = 0 if s >= 256 else s
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    path.write_bytes(header + entries + b"".join(images))
    return path


# ------------------------------------------------------------------------------
# Steps
# ------------------------------------------------------------------------------
def check_python() -> None:
    banner(1, "Checking Python")
    print(f"  Python {sys.version.split()[0]} ({struct.calcsize('P') * 8}-bit) at {sys.executable}")
    if sys.version_info < (3, 10):
        raise SystemExit("  [ERROR] Python 3.10 or newer is required.")
    if sys.version_info >= (3, 14):
        print("  [WARN] TensorFlow may not publish wheels for this Python version yet; the ONNX conversion\n"
              "         (step 4) could be skipped. Python 3.11 or 3.12 is the safest choice.")


def install_dependencies() -> None:
    banner(2, "Checking dependencies (installing only what is missing)")
    subprocess.call([sys.executable, "-m", "pip", "--version"], cwd=str(ROOT))
    print("\n  Application:")
    ensure_packages(RUNTIME_PACKAGES, "application")
    print("\n  Build:")
    ensure_packages(BUILD_PACKAGES, "build")
    if RUN_TESTS_BEFORE_BUILD:
        print("\n  Tests:")
        ensure_packages(TEST_PACKAGES[:2], "test")
        ensure_packages(TEST_PACKAGES[2:], "test reference", required=False, protect_installed=True)
    print("\n  [OK] Dependencies checked.")


def ensure_icon() -> Path:
    banner(3, "Application icon")
    icon = (ROOT / ICON_PATH).resolve()
    if icon.is_file():
        print(f"  [OK] Using icon: {icon}")
    else:
        generate_fallback_icon(icon)
        print(f"  [INFO] Icon not found; generated a fallback icon: {icon}")
    return icon


def default_model_id() -> str:
    sys.path.insert(0, str(ROOT / "src"))
    from audio_similarity_grouper.settings import DEFAULT_YAMNET_MODEL_ID
    return DEFAULT_YAMNET_MODEL_ID


def existing_onnx_model(model_id: str) -> tuple[Path | None, dict]:
    model = (ROOT / ONNX_MODEL_PATH).resolve()
    meta_file = model.with_name("yamnet.onnx.json")
    if not model.is_file() or not meta_file.is_file():
        return None, {}
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, {}
    return (model, meta) if meta.get("source_model_id") == model_id else (None, meta)


def prepare_onnx_model() -> Path | None:
    banner(4, "YAMNet model for ONNX Runtime (converted once, verified against TensorFlow)")
    model_id = default_model_id()
    model, meta = existing_onnx_model(model_id)
    if model:
        print(f"  [OK] Reusing the verified ONNX model ({format_size(model.stat().st_size)}):\n       {model}")
        print(f"       Converted on {meta.get('created', '?')} with TensorFlow {meta.get('tensorflow_version', '?')}"
              f" | cosine similarity {meta.get('min_cosine', '?')}"
              f" | largest relative difference {meta.get('max_rel_diff', meta.get('max_abs_diff', '?'))}")
        print("       (Delete it to force a new conversion.)")
        return model
    if meta:
        print(f"  [INFO] The existing ONNX model was converted from '{meta.get('source_model_id')}', not "
              f"'{model_id}'. Converting again.")
    if not CONVERT_MODEL_TO_ONNX:
        print("  [SKIP] CONVERT_MODEL_TO_ONNX = False")
        return None
    print("  Conversion tools (build time only, never bundled):")
    if not ensure_packages(CONVERSION_PACKAGES, "conversion", required=False, protect_installed=True):
        print("  [WARN] The conversion tools are not available: the application will use TensorFlow.")
        return None
    started = time.perf_counter()
    code = run([sys.executable, str(ROOT / "tools" / "convert_yamnet_to_onnx.py"), "--model-id", model_id,
                "--output", str((ROOT / ONNX_MODEL_PATH).resolve())])
    model, _ = existing_onnx_model(model_id)
    if code != 0 or model is None:
        print("  [WARN] The ONNX conversion failed or did not pass verification: the application will use\n"
              "         TensorFlow (larger 'dist' folder). Read the messages above.")
        return None
    print(f"  [OK] ONNX model ready in {time.perf_counter() - started:,.1f} seconds.")
    return model


def run_tests() -> None:
    banner(5, "Running automated tests (pytest)")
    if not RUN_TESTS_BEFORE_BUILD:
        print("  [SKIP] RUN_TESTS_BEFORE_BUILD = False")
        return
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")  # No windows flash on screen while testing.
    if run([sys.executable, "-m", "pytest", "-q", "tests"], env=env) != 0:
        print("\n  [ERROR] Some tests failed (details above).")
        if not ask_yes_no("Build anyway?"):
            raise SystemExit("  Build stopped. Fix the tests or set RUN_TESTS_BEFORE_BUILD = False.")
        print("  [WARN] Continuing despite the failed tests.")
    else:
        print("  [OK] All tests passed.")


def should_bundle_tensorflow(onnx_model: Path | None) -> bool:
    if BUNDLE_TENSORFLOW is True:
        return True
    if BUNDLE_TENSORFLOW is False:
        if onnx_model is None:
            raise SystemExit("  [ERROR] BUNDLE_TENSORFLOW = False but no ONNX model is available: the built\n"
                             "          application would have no inference engine.")
        return False
    return onnx_model is None


def build(icon: Path, onnx_model: Path | None) -> Path:
    bundle_tf = should_bundle_tensorflow(onnx_model)
    banner(6, f"Compiling with PyInstaller ({'--onefile' if BUILD_ONEFILE else '--onedir'}, "
              f"{'WITH TensorFlow' if bundle_tf else 'ONNX Runtime, without TensorFlow'})")
    sep = os.pathsep
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--noupx",
           "--name", APP_EXE_NAME, "--icon", str(icon),
           "--onefile" if BUILD_ONEFILE else "--onedir",
           "--paths", str(ROOT / "src"),
           "--add-data", f"{icon}{sep}assets",
           "--collect-submodules", "audio_similarity_grouper",
           "--hidden-import", "soxr", "--hidden-import", "soundfile",
           "--hidden-import", "blake3", "--hidden-import", "xxhash"]
    if onnx_model is not None:
        cmd += ["--add-data", f"{onnx_model}{sep}assets",
                "--add-data", f"{onnx_model.with_name('yamnet.onnx.json')}{sep}assets"]
    import importlib.util
    if importlib.util.find_spec("_soundfile_data") is not None:  # libsndfile DLL shipped by the wheel
        cmd += ["--collect-binaries", "_soundfile_data", "--collect-data", "_soundfile_data"]
    for dist in METADATA_PACKAGES:  # Lets 'About' and 'Check Dependencies' show library versions.
        cmd += ["--copy-metadata", dist]
    excluded = list(EXCLUDED_MODULES)
    if bundle_tf:
        cmd += ["--hidden-import", "tensorflow", "--hidden-import", "kagglehub",
                "--collect-all", "kagglehub", "--collect-data", "tensorflow"]
    else:
        excluded += TENSORFLOW_MODULES
    for module in excluded:
        cmd += ["--exclude-module", module]
    cmd.append(str(ROOT / ENTRY_SCRIPT))
    if run(cmd) != 0:
        raise SystemExit("  [ERROR] PyInstaller failed. Read the messages above.")

    exe_name = APP_EXE_NAME + (".exe" if os.name == "nt" else "")
    exe = ROOT / "dist" / exe_name if BUILD_ONEFILE else ROOT / "dist" / APP_EXE_NAME / exe_name
    if not exe.exists():
        raise SystemExit(f"  [ERROR] Expected executable not found: {exe}")
    prune_unused_qt_files(exe)
    return exe


def folder_stats(folder: Path) -> tuple[int, int, int]:
    """(bytes, files, folders) of a folder, not following symbolic links (Linux builds use them)."""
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
                size = folder_stats(target)[0] if target.is_dir() and not target.is_symlink() else \
                    (0 if target.is_symlink() else target.stat().st_size)
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target)
                else:
                    target.unlink()
                removed.append(target.relative_to(exe.parent))
                freed += size
    if removed:
        print(f"  [OK] Removed {len(removed):,} unused Qt file(s)/folder(s), {format_size(freed)}:")
        for path in sorted(set(removed))[:12]:
            print(f"         {path}")
        if len(removed) > 12:
            print(f"         ... and {len(removed) - 12:,} more")


def self_test(exe: Path) -> None:
    banner(7, "Self-test of the built executable (headless)")
    if RUN_SELF_TEST_AFTER_BUILD:
        env = dict(os.environ)
        if os.name != "nt" and not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY"):
            env["QT_QPA_PLATFORM"] = "offscreen"
        report_file = Path(tempfile.gettempdir()) / f"{APP_EXE_NAME}.selftest.{os.getpid()}.json"
        report_file.unlink(missing_ok=True)
        print(f"  > {exe.name} --self-test", flush=True)
        try:
            code = subprocess.call([str(exe), "--self-test", str(report_file)], cwd=str(exe.parent), env=env,
                                   timeout=600)
        except subprocess.TimeoutExpired:
            raise SystemExit("  [ERROR] The self-test did not finish within 10 minutes.")
        if not report_file.is_file():
            raise SystemExit(f"  [ERROR] The executable exited with code {code} without writing its report.")
        report = json.loads(report_file.read_text(encoding="utf-8"))
        report_file.unlink(missing_ok=True)
        for c in report["checks"]:
            print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}")
            detail = c["detail"]
            if isinstance(detail, dict):
                detail = ", ".join(f"{k}: {v}" for k, v in detail.items() if k not in ("onnx_metadata",))
            print(f"         {detail}")
            if not c["ok"] and c.get("traceback"):
                print("         " + c["traceback"].replace("\n", "\n         "))
        print(f"  TensorFlow bundled: {'yes' if report.get('tensorflow_bundled') else 'no'}")
        if not report["ok"]:
            raise SystemExit("  [ERROR] The built executable failed its self-test (details above).")
        print("  [OK] The executable works.")
    else:
        print("  [SKIP] RUN_SELF_TEST_AFTER_BUILD = False")
    target = exe if BUILD_ONEFILE else exe.parent
    size, files, folders = (exe.stat().st_size, 1, 0) if BUILD_ONEFILE else folder_stats(target)
    print(f"\n  Output size: {format_size(size)} ({files:,} files, {folders:,} folders)")


def main() -> int:
    code = 0
    try:
        os.chdir(ROOT)
        check_python()
        install_dependencies()
        icon = ensure_icon()
        onnx_model = prepare_onnx_model()
        run_tests()
        exe = build(icon, onnx_model)
        self_test(exe)
        banner(None, "BUILD SUCCEEDED")
        print(f"  Executable: {exe}")
        if not BUILD_ONEFILE:
            print(f"  Distribute the whole folder: {exe.parent}")
        old = ROOT / "dist" / "AcousticMusicGrouper"
        if old.exists():
            print(f"  [INFO] An old build with the previous name still exists and can be deleted:\n         {old}")
    except SystemExit as ex:
        code = ex.code if isinstance(ex.code, int) else 1
        if not isinstance(ex.code, int) and ex.code:
            print(ex.code)
        banner(None, "BUILD FAILED")
    except Exception as ex:  # noqa: BLE001
        code = 1
        print(f"  [FATAL] {type(ex).__name__}: {ex}")
        banner(None, "BUILD FAILED")
    finally:
        try:
            input("\nPress Enter to exit...")
        except EOFError:
            pass
    return code


if __name__ == "__main__":
    sys.exit(main())
