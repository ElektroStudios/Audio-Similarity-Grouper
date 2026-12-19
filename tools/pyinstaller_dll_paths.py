"""Frozen Windows runtime: locate wheel DLLs and preload verified MSVC aliases."""
import os
import sys
from pathlib import Path

if os.name == "nt" and getattr(sys, "frozen", False):
    # Run before other runtime hooks can import native scientific libraries.
    from audio_similarity_grouper.startup import configure_openblas_threads

    configure_openblas_threads()
    # Keep handles alive for the process lifetime, not just the runtime hook.
    _handles = []
    _internal = Path(sys._MEIPASS)
    for _name in ("numpy.libs", "scipy.libs"):
        _directory = _internal / _name
        if _directory.is_dir():
            _handles.append(os.add_dll_directory(str(_directory)))
    sys._asg_native_dll_directory_handles = _handles

    # Only the builder's SHA-256-verified aliases are preloaded. This is local
    # to the application process; no files or system search paths are changed.
    _manifest = _internal / "asg-native-aliases.json"
    if _manifest.is_file():
        import ctypes
        import json
        _aliases = json.loads(_manifest.read_text(encoding="utf-8"))
        _modules = []
        for _relative in _aliases:
            _path = Path(_relative)
            if (len(_path.parts) != 2 or _path.parts[0] not in ("numpy.libs", "scipy.libs")
                    or not _path.name.lower().startswith("msvcp140-") or _path.suffix.lower() != ".dll"):
                raise RuntimeError("Invalid packaged native DLL alias.")
            _modules.append(ctypes.WinDLL(str(_internal / _path)))
        sys._asg_native_alias_handles = _modules
