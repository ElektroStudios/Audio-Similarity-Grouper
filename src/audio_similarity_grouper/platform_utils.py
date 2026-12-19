"""
OS integration: FFmpeg detection, DWM title bar theming, taskbar progress (ITaskbarList3), sleep prevention,
folder locks, process memory counters and power actions. Every Windows API call degrades to a no-op elsewhere.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

IS_WINDOWS = os.name == "nt"
CREATE_NO_WINDOW = 0x08000000 if IS_WINDOWS else 0

# SetThreadExecutionState flags
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040

# DwmSetWindowAttribute: 20 since Windows 10 20H1 (build 18985+), 19 on Windows 10 1809-1909.
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1 = 19
WM_NCACTIVATE = 0x0086
SWP_NOSIZE, SWP_NOMOVE, SWP_NOZORDER, SWP_NOACTIVATE, SWP_FRAMECHANGED = 0x1, 0x2, 0x4, 0x10, 0x20


# ==============================================================================
# PRIVATE, FULLY DECLARED WIN32 FUNCTIONS
# (own WinDLL instances: setting restype/argtypes on ctypes.windll.* would change them process-wide)
# ==============================================================================
_DLLS: dict = {}


def _win32():
    """Returns a namespace of declared Win32 functions (Windows only; cached)."""
    if "ns" in _DLLS:
        return _DLLS["ns"]
    from types import SimpleNamespace
    user32 = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    dwmapi = ctypes.WinDLL("dwmapi")  # type: ignore[attr-defined]
    ole32 = ctypes.WinDLL("ole32")  # type: ignore[attr-defined]

    def declare(fn, restype, *argtypes):
        fn.restype, fn.argtypes = restype, list(argtypes)
        return fn

    ns = SimpleNamespace(
        IsWindow=declare(user32.IsWindow, wintypes.BOOL, wintypes.HWND),
        GetWindowThreadProcessId=declare(user32.GetWindowThreadProcessId, wintypes.DWORD, wintypes.HWND,
                                         ctypes.POINTER(wintypes.DWORD)),
        GetForegroundWindow=declare(user32.GetForegroundWindow, wintypes.HWND),
        SendMessageW=declare(user32.SendMessageW, wintypes.LPARAM, wintypes.HWND, wintypes.UINT,
                             wintypes.WPARAM, wintypes.LPARAM),
        SetWindowPos=declare(user32.SetWindowPos, wintypes.BOOL, wintypes.HWND, wintypes.HWND, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT),
        DwmSetWindowAttribute=declare(dwmapi.DwmSetWindowAttribute, ctypes.c_long, wintypes.HWND,
                                      wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD),
        CreateFileW=declare(kernel32.CreateFileW, wintypes.HANDLE, wintypes.LPCWSTR, wintypes.DWORD,
                            wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE),
        CloseHandle=declare(kernel32.CloseHandle, wintypes.BOOL, wintypes.HANDLE),
        CoInitialize=declare(ole32.CoInitialize, ctypes.c_long, ctypes.c_void_p),
        CoUninitialize=declare(ole32.CoUninitialize, None),
        CoCreateInstance=declare(ole32.CoCreateInstance, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p,
                                 wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
        CLSIDFromString=declare(ole32.CLSIDFromString, ctypes.c_long, wintypes.LPCWSTR, ctypes.c_void_p),
        GetCurrentProcess=declare(kernel32.GetCurrentProcess, wintypes.HANDLE),
        K32GetProcessMemoryInfo=declare(kernel32.K32GetProcessMemoryInfo, wintypes.BOOL, wintypes.HANDLE,
                                        ctypes.c_void_p, wintypes.DWORD),
        SetThreadExecutionState=declare(kernel32.SetThreadExecutionState, ctypes.c_uint32, ctypes.c_uint32),
    )
    _DLLS["ns"] = ns
    return ns


def is_own_window(hwnd: int) -> bool:
    """
    True only for a real top-level window handle that belongs to THIS process. Guards every call that sends
    messages or sets state on an HWND: under Qt's 'offscreen' platform (used by the test suite) winId() is a
    small counter, not an HWND, and could coincide with another application's window.
    """
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        api = _win32()
        if not api.IsWindow(int(hwnd)):
            return False
        pid = wintypes.DWORD(0)
        api.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
        return pid.value == os.getpid()
    except (AttributeError, OSError, ValueError, OverflowError):
        return False


# ==============================================================================
# FFMPEG
# ==============================================================================
def detect_ffmpeg(configured_path: str = "") -> str | None:
    """Returns the configured FFmpeg executable if it exists, else the one found on PATH, else None."""
    configured_path = (configured_path or "").strip().strip('"')
    if configured_path:
        p = Path(configured_path)
        return str(p) if p.is_file() else None
    return shutil.which("ffmpeg")


def configure_ffmpeg(ffmpeg_exe: str) -> None:
    """Prepends the FFmpeg directory to PATH (for any library that looks for 'ffmpeg' on PATH)."""
    ffmpeg_dir = str(Path(ffmpeg_exe).parent)
    current = os.environ.get("PATH", "")
    if ffmpeg_dir not in current.split(os.pathsep):
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + current


def ffmpeg_version(ffmpeg_exe: str) -> str:
    """Returns the first line of 'ffmpeg -version' or an error description."""
    try:
        out = subprocess.run([ffmpeg_exe, "-version"], capture_output=True, text=True, timeout=10,
                             creationflags=CREATE_NO_WINDOW)
        line = (out.stdout or out.stderr).splitlines()
        return line[0] if line else "unknown version"
    except (OSError, subprocess.SubprocessError) as ex:
        return f"error: {ex}"


# ==============================================================================
# DWM TITLE BAR
# ==============================================================================
def windows_build() -> int:
    if not IS_WINDOWS:
        return 0
    try:
        return int(sys.getwindowsversion().build)  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        return 0


def dark_mode_attribute(build: int | None = None) -> int:
    build = windows_build() if build is None else build
    return DWMWA_USE_IMMERSIVE_DARK_MODE if build >= 18985 else DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1


def set_dark_title_bar(hwnd: int, dark: bool, force_redraw: bool = True) -> bool:
    """
    Applies the immersive dark title bar via DwmSetWindowAttribute (attribute 20, or 19 on old builds) and
    forces Windows 10 to repaint the non-client area immediately (it otherwise waits for an activation
    change, which is why the title bar only updated after minimizing/maximizing).
    """
    if not is_own_window(hwnd):
        return False
    try:
        api = _win32()
        value = ctypes.c_int(1 if dark else 0)
        primary = dark_mode_attribute()
        ok = False
        for attr in (primary, DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1 if primary == 20 else 20):
            if api.DwmSetWindowAttribute(int(hwnd), attr, ctypes.byref(value), ctypes.sizeof(value)) == 0:
                ok = True
                break
        if ok and force_redraw:
            active = api.GetForegroundWindow() == int(hwnd)
            api.SendMessageW(int(hwnd), WM_NCACTIVATE, 0 if active else 1, 0)
            api.SendMessageW(int(hwnd), WM_NCACTIVATE, 1 if active else 0, 0)
            api.SetWindowPos(int(hwnd), None, 0, 0, 0, 0,
                             SWP_NOSIZE | SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED)
        return ok
    except (AttributeError, OSError, ValueError, OverflowError):
        return False


# ==============================================================================
# TASKBAR PROGRESS (ITaskbarList3 through raw COM vtable calls)
# ==============================================================================
class GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8)]

    @classmethod
    def from_string(cls, text: str) -> "GUID":
        g = cls()
        hr = _win32().CLSIDFromString(text, ctypes.byref(g))
        if hr != 0:
            raise OSError(f"CLSIDFromString failed: 0x{hr & 0xFFFFFFFF:08X}")
        return g


CLSID_TASKBARLIST = "{56FDF344-FD6D-11d0-958A-006097C9A090}"
IID_ITASKBARLIST3 = "{EA1AFB91-9E28-4B86-90E9-9E9F8A5EEFAF}"
TBPF_NOPROGRESS, TBPF_INDETERMINATE, TBPF_NORMAL, TBPF_ERROR, TBPF_PAUSED = 0x0, 0x1, 0x2, 0x4, 0x8
TASKBAR_STATES = {"none": TBPF_NOPROGRESS, "indeterminate": TBPF_INDETERMINATE, "normal": TBPF_NORMAL,
                  "error": TBPF_ERROR, "paused": TBPF_PAUSED}


class TaskbarProgress:
    """Shows progress on the application's taskbar button (green / yellow paused / red error)."""
    # ITaskbarList3 vtable indices: IUnknown(0-2), HrInit=3, ..., SetProgressValue=9, SetProgressState=10.
    _HRINIT, _SET_VALUE, _SET_STATE, _RELEASE = 3, 9, 10, 2

    def __init__(self) -> None:
        self._ptr = None
        self._com_initialized = False
        self.state = "none"
        if not IS_WINDOWS:
            return
        try:
            api = _win32()
            # S_OK (0) or S_FALSE (1, already initialized by Qt) must both be balanced by CoUninitialize.
            self._com_initialized = api.CoInitialize(None) in (0, 1)
            clsid, iid = GUID.from_string(CLSID_TASKBARLIST), GUID.from_string(IID_ITASKBARLIST3)
            ptr = ctypes.c_void_p()
            hr = api.CoCreateInstance(ctypes.byref(clsid), None, 1, ctypes.byref(iid), ctypes.byref(ptr))
            if hr != 0 or not ptr.value:
                raise OSError(f"CoCreateInstance(TaskbarList) failed: 0x{hr & 0xFFFFFFFF:08X}")
            self._ptr = ptr
            self._call(self._HRINIT, ctypes.HRESULT)
        except (AttributeError, OSError):
            self._ptr = None
            self._uninitialize()

    def _uninitialize(self) -> None:
        if self._com_initialized:
            self._com_initialized = False
            try:
                _win32().CoUninitialize()
            except (AttributeError, OSError):
                pass

    def _method(self, index: int, *argtypes):
        vtable = ctypes.cast(self._ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        proto = ctypes.WINFUNCTYPE(ctypes.HRESULT, ctypes.c_void_p, *argtypes)
        return proto(vtable[index])

    def _call(self, index: int, _restype, *args) -> None:
        self._method(index)(self._ptr)

    @property
    def available(self) -> bool:
        return self._ptr is not None

    def set_state(self, hwnd: int, state: str) -> None:
        self.state = state
        if not self._ptr or not is_own_window(hwnd):
            return
        try:
            self._method(self._SET_STATE, wintypes.HWND, ctypes.c_int)(
                self._ptr, wintypes.HWND(int(hwnd)), TASKBAR_STATES.get(state, TBPF_NOPROGRESS))
        except OSError:
            pass

    def set_value(self, hwnd: int, done: int, total: int) -> None:
        if not self._ptr or total <= 0 or not is_own_window(hwnd):
            return
        try:
            self._method(self._SET_VALUE, wintypes.HWND, ctypes.c_ulonglong, ctypes.c_ulonglong)(
                self._ptr, wintypes.HWND(int(hwnd)), max(0, int(done)), int(total))
        except OSError:
            pass

    def close(self) -> None:
        if self._ptr:
            try:
                self._method(self._RELEASE)(self._ptr)
            except OSError:
                pass
            self._ptr = None
        self._uninitialize()


# ==============================================================================
# FOLDER LOCKS (prevent accidental deletion/rename of folders in use)
# ==============================================================================
class FolderLock:
    """
    Opens directory handles WITHOUT FILE_SHARE_DELETE while an operation runs, so the folders cannot be
    deleted or renamed from Explorer by accident. Files inside remain fully accessible. No-op off Windows.
    """
    FILE_LIST_DIRECTORY = 0x0001
    FILE_SHARE_READ, FILE_SHARE_WRITE = 0x1, 0x2
    OPEN_EXISTING = 3
    FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    def __init__(self, *folders) -> None:
        self.folders = [Path(f) for f in folders if f]
        self._handles: list[int] = []

    def lock(self, folder: Path) -> bool:
        if not IS_WINDOWS or not Path(folder).is_dir():
            return False
        try:
            handle = _win32().CreateFileW(str(folder), self.FILE_LIST_DIRECTORY,
                                          self.FILE_SHARE_READ | self.FILE_SHARE_WRITE, None,
                                          self.OPEN_EXISTING, self.FILE_FLAG_BACKUP_SEMANTICS, None)
            if handle and handle != self.INVALID_HANDLE_VALUE:
                self._handles.append(handle)
                return True
        except (AttributeError, OSError):
            pass
        return False

    def release(self) -> None:
        if IS_WINDOWS:
            for h in self._handles:
                try:
                    _win32().CloseHandle(h)
                except (AttributeError, OSError):
                    pass
        self._handles.clear()

    def __enter__(self) -> "FolderLock":
        for f in self.folders:
            self.lock(f)
        return self

    def __exit__(self, *exc) -> None:
        self.release()


# ==============================================================================
# PROCESS MEMORY
# ==============================================================================
class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


def process_memory() -> tuple[int, int]:
    """Returns (private_bytes, working_set_bytes) of the current process (0, 0 if unavailable)."""
    if IS_WINDOWS:
        try:
            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(counters)
            api = _win32()
            ok = api.K32GetProcessMemoryInfo(api.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
            if ok:
                return int(counters.PrivateUsage), int(counters.WorkingSetSize)
        except (AttributeError, OSError):
            pass
        return 0, 0
    try:
        fields = {}
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                key, _, value = line.partition(":")
                if key in ("VmRSS", "RssAnon", "VmSwap"):
                    fields[key] = int(value.split()[0]) * 1024
        return fields.get("RssAnon", 0) + fields.get("VmSwap", 0), fields.get("VmRSS", 0)
    except (OSError, ValueError):
        return 0, 0


# ==============================================================================
# POWER / SLEEP / SOUND
# ==============================================================================
def set_prevent_sleep(enabled: bool) -> bool:
    """Prevents (or re-allows) system sleep while a long task runs, via SetThreadExecutionState."""
    if not IS_WINDOWS:
        return False
    try:
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED if enabled else 0)
        return bool(_win32().SetThreadExecutionState(flags))
    except (AttributeError, OSError):
        return False


def sleep_pc() -> None:
    if IS_WINDOWS:
        powrprof = ctypes.WinDLL("powrprof")  # type: ignore[attr-defined]
        powrprof.SetSuspendState.restype = wintypes.BOOLEAN
        powrprof.SetSuspendState.argtypes = [wintypes.BOOLEAN, wintypes.BOOLEAN, wintypes.BOOLEAN]
        powrprof.SetSuspendState(False, True, False)
    elif sys.platform == "darwin":
        subprocess.Popen(["pmset", "sleepnow"])
    else:
        subprocess.Popen(["systemctl", "suspend"])


def shutdown_pc() -> None:
    if IS_WINDOWS:
        subprocess.Popen(["shutdown", "/s", "/t", "0"], creationflags=CREATE_NO_WINDOW)
    elif sys.platform == "darwin":
        subprocess.Popen(["osascript", "-e", 'tell app "System Events" to shut down'])
    else:
        subprocess.Popen(["systemctl", "poweroff"])


def play_notification_sound() -> None:
    if IS_WINDOWS:
        try:
            import winsound
            winsound.MessageBeep(winsound.MB_ICONASTERISK)
            return
        except (ImportError, RuntimeError):
            pass
    try:
        from PySide6.QtWidgets import QApplication
        QApplication.beep()
    except ImportError:  # pragma: no cover
        pass


def package_version(dist: str, module: str | None = None) -> str | None:
    """
    Installed version of a package: its metadata (copied into the frozen app by build.py) or, as a fallback,
    the __version__ of the module when it is already imported. Never imports a module just to ask.
    """
    import importlib.metadata
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        if dist == "PySide6":
            try:
                return importlib.metadata.version("PySide6-Essentials")
            except importlib.metadata.PackageNotFoundError:
                pass
        mod = sys.modules.get(module or dist)
        return getattr(mod, "__version__", None) if mod is not None else None
