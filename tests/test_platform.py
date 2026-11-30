"""OS integration helpers (Windows APIs degrade to safe no-ops elsewhere)."""

import pytest

from audio_similarity_grouper import platform_utils as pu


def test_dark_mode_attribute_depends_on_windows_build():
    assert pu.dark_mode_attribute(17763) == 19  # Windows 10 1809
    assert pu.dark_mode_attribute(18363) == 19  # Windows 10 1909
    assert pu.dark_mode_attribute(19045) == 20  # Windows 10 22H2
    assert pu.dark_mode_attribute(22631) == 20  # Windows 11


def test_process_memory_reports_private_and_working_set():
    private, ws = pu.process_memory()
    assert private > 0 and ws > 0


def test_folder_lock_and_taskbar_are_safe_everywhere(tmp_path):
    with pu.FolderLock(tmp_path, tmp_path / "missing") as lock:
        assert (tmp_path / "f.txt").write_text("ok") == 2  # Files inside stay writable.
    assert lock._handles == []
    tb = pu.TaskbarProgress()
    tb.set_state(0, "normal")
    tb.set_value(0, 1, 2)
    assert tb.state == "normal"
    tb.close()
    if not pu.IS_WINDOWS:
        assert not tb.available and not pu.set_dark_title_bar(1, True) and not pu.set_prevent_sleep(True)


def test_window_calls_ignore_handles_that_are_not_ours():
    """Qt's 'offscreen' platform returns small counters from winId(); they must never reach Win32 calls."""
    for fake in (0, 1, 2, 7, 42, 65536):
        assert not pu.is_own_window(fake)
        assert not pu.set_dark_title_bar(fake, True)


def test_win32_declarations_do_not_leak_into_ctypes_windll():
    with pu.FolderLock("."):
        pass
    pu.process_memory()
    pu.set_prevent_sleep(False)
    if pu.IS_WINDOWS:
        import ctypes
        assert ctypes.windll.kernel32.CreateFileW.restype is ctypes.c_int  # Untouched process-wide default.
        assert ctypes.windll.kernel32.CreateFileW.argtypes is None


@pytest.mark.skipif(not pu.IS_WINDOWS, reason="Windows directory handles")
def test_folder_lock_blocks_deleting_the_folder_but_not_its_files(tmp_path):
    import os
    folder = tmp_path / "locked"
    folder.mkdir()
    (folder / "song.mp3").write_bytes(b"x")
    with pu.FolderLock(folder) as lock:
        assert len(lock._handles) == 1
        (folder / "song.mp3").rename(folder / "renamed.mp3")  # Files inside remain usable.
        (folder / "renamed.mp3").unlink()
        with pytest.raises(PermissionError):
            os.rename(folder, tmp_path / "moved")
    os.rename(folder, tmp_path / "moved")  # Released.


@pytest.mark.skipif(not pu.IS_WINDOWS, reason="Windows process memory counters")
def test_windows_memory_counters_are_plausible():
    private, ws = pu.process_memory()
    assert 10 * 1024 * 1024 < private < 64 * 1024 ** 3 and 10 * 1024 * 1024 < ws < 64 * 1024 ** 3
