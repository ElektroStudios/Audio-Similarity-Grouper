"""
Path helpers: paths typed by the user (relative paths, environment variables) and Windows long paths.

Windows limits classic paths to 260 characters (MAX_PATH) unless the system-wide 'LongPathsEnabled' policy is on.
Extended-length paths ('\\\\?\\C:\\...' and '\\\\?\\UNC\\Server\\Share\\...') bypass that limit in every Win32
file API, whatever the policy. The application converts each ROOT folder (input and output) to its
extended form ONCE; every file found under it, and every destination built from it, inherits the extended form
without being converted again. Paths are converted back to their standard form only where people read them
(activity log, tables, exported files, playlists) or where they are stored as keys.

The string functions follow Windows rules on every platform (they use 'ntpath'), so they are testable anywhere.
"""

from __future__ import annotations

import ntpath
import os
import re
import sys
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"
EXTENDED_PATH_PREFIX = "\\\\?\\"
EXTENDED_UNC_PATH_PREFIX = "\\\\?\\UNC\\"
DEVICE_PATH_PREFIX = "\\\\.\\"


# ==============================================================================
# PATHS TYPED BY THE USER
# ==============================================================================
def resolve_user_path(text: str, base_dir: Path | str) -> str:
    """
    Absolute, normalized form of a path typed by the user. Environment variables ('%USERPROFILE%', '$HOME') and
    '~' are expanded; relative paths ('.\\..\\cache.db', 'Music') are resolved against 'base_dir' (the
    application folder), never against the unpredictable current directory. Empty text stays empty.
    """
    if not text or not text.strip():
        return ""
    value = os.path.expanduser(os.path.expandvars(text.strip().strip('"')))
    if value.startswith((EXTENDED_PATH_PREFIX, DEVICE_PATH_PREFIX)):
        return value  # Literal by definition: never modified.
    if not os.path.isabs(value):
        value = os.path.join(str(base_dir), value)
    return os.path.abspath(value)


def looks_like_path(text: str) -> bool:
    """True when the text contains a folder separator (as opposed to a bare command name such as 'ffmpeg')."""
    return any(sep in text for sep in ("\\", "/")) or text.startswith(".")


# ==============================================================================
# WINDOWS EXTENDED-LENGTH PATHS
# ==============================================================================
def _is_directory_separator(c: str) -> bool:
    return c in ("\\", "/")


def is_drive_rooted_path(value: str) -> bool:
    """True for 'C:\\...' or 'C:/...' (a drive letter, a colon and a separator)."""
    return (len(value) >= 3 and value[0].isascii() and value[0].isalpha() and value[1] == ":"
            and _is_directory_separator(value[2]))


def is_path_fully_qualified(value: str) -> bool:
    """
    True for drive-rooted paths ('C:\\Folder') and UNC paths with a non-empty server AND share
    ('\\\\Server\\Share'), accepting forward slashes. Relative, drive-relative ('C:File.txt') and root-relative
    ('\\Folder') paths depend on the current directory and are not fully qualified.
    """
    if len(value) >= 2 and _is_directory_separator(value[0]) and _is_directory_separator(value[1]):
        server_end = min((i for i in (value.find("\\", 2), value.find("/", 2)) if i >= 0), default=-1)
        if server_end <= 2 or server_end >= len(value) - 1:
            return False
        share_end = min((i for i in (value.find("\\", server_end + 1), value.find("/", server_end + 1)) if i >= 0),
                        default=-1)
        return share_end == -1 or share_end > server_end + 1
    return is_drive_rooted_path(value)


def _full_path(value: str) -> str:
    """Windows normalization (GetFullPathNameW on Windows: '/' -> '\\', '.' and '..', trailing dots/spaces)."""
    if IS_WINDOWS:
        return os.path.abspath(value)
    return ntpath.normpath(value.replace("/", "\\"))  # Same rules except trailing dots/spaces (tests only).


def to_extended_path(standard_path: str) -> str:
    """
    'C:\\Folder\\File.txt' -> '\\\\?\\C:\\Folder\\File.txt' and '\\\\Server\\Share' -> '\\\\?\\UNC\\Server\\Share'.
    The path is fully normalized first, exactly as Windows would do, because the prefix disables Windows' own
    normalization. Returned unchanged: empty, already extended, device ('\\\\.\\'), not fully qualified or
    malformed paths (the following I/O operation then reports the problem).
    """
    if not standard_path or not standard_path.strip():
        return standard_path
    if standard_path.startswith((EXTENDED_PATH_PREFIX, DEVICE_PATH_PREFIX)):
        return standard_path
    if not is_path_fully_qualified(standard_path):
        return standard_path
    try:
        full = _full_path(standard_path)
    except (OSError, ValueError):
        return standard_path
    if full.startswith("\\\\"):
        return EXTENDED_UNC_PATH_PREFIX + full[2:]
    return EXTENDED_PATH_PREFIX + full


def to_standard_path(extended_path: str) -> str:
    """
    '\\\\?\\C:\\Folder' -> 'C:\\Folder' and '\\\\?\\UNC\\Server\\Share' -> '\\\\Server\\Share'. Extended paths
    without a standard equivalent (volume GUID or GLOBALROOT paths, a bare 'C:') are returned unchanged.
    """
    if not extended_path:
        return extended_path
    if extended_path[:len(EXTENDED_UNC_PATH_PREFIX)].upper() == EXTENDED_UNC_PATH_PREFIX.upper():
        ordinary = "\\\\" + extended_path[len(EXTENDED_UNC_PATH_PREFIX):]
        return ordinary if is_path_fully_qualified(ordinary) else extended_path
    if extended_path.startswith(EXTENDED_PATH_PREFIX):
        local = extended_path[len(EXTENDED_PATH_PREFIX):]
        if is_drive_rooted_path(local):
            return local
    return extended_path


# ==============================================================================
# WHAT THE APPLICATION USES
# ==============================================================================
def io_path(path: Path | str) -> Path:
    """
    Path for file-system operations: the extended form on Windows (no 260-character limit), unchanged
    elsewhere. Call it once per ROOT folder; paths built from the result are extended already.
    """
    text = str(path)
    return Path(to_extended_path(text)) if IS_WINDOWS else Path(text)


def display_path(path: Path | str) -> str:
    """Standard form of a path, for people (log, tables, exports, playlists) and for stored keys."""
    return to_standard_path(str(path))


_EXTENDED_IN_TEXT = re.compile(r"\\\\\?\\(UNC\\|(?=[A-Za-z]:[\\/]))", re.IGNORECASE)


def display_text(text: str) -> str:
    """Replaces every extended path inside a message with its standard form."""
    if "\\\\?\\" not in text:
        return text
    return _EXTENDED_IN_TEXT.sub(lambda m: "\\\\" if m.group(1) else "", text)
