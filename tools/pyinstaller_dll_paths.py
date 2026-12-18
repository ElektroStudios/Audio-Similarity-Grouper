"""Frozen Windows runtime: locate the original wheel-relative BLAS DLLs."""
import os
import sys
from pathlib import Path

if os.name == "nt" and getattr(sys, "frozen", False):
    # Keep handles alive for the process lifetime, not just the runtime hook.
    _handles = []
    _internal = Path(sys._MEIPASS)
    for _name in ("numpy.libs", "scipy.libs"):
        _directory = _internal / _name
        if _directory.is_dir():
            _handles.append(os.add_dll_directory(str(_directory)))
    sys._asg_native_dll_directory_handles = _handles
