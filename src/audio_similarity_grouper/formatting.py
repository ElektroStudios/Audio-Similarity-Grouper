"""Human-readable number, byte-size and duration formatting helpers."""

from __future__ import annotations

import ctypes
import math
import os
import re

# Shlwapi.dll StrFormatByteSizeEx flag: round to the nearest displayed digit.
SFBS_FLAGS_ROUND_TO_NEAREST_DISPLAYED_DIGIT = 1

_strformat_fn = None
_strformat_checked = False


def format_int(value: int | float) -> str:
    """Formats an integer with thousands separators (e.g., 12986 -> '12,986')."""
    return f"{int(value):,}"


def format_float(value: float, decimals: int = 2) -> str:
    """Formats a float with thousands separators and a fixed number of decimals."""
    return f"{float(value):,.{decimals}f}"


def _get_strformatbytesizeex():
    """Returns the native StrFormatByteSizeEx function on Windows, or None elsewhere."""
    global _strformat_fn, _strformat_checked
    if _strformat_checked:
        return _strformat_fn
    _strformat_checked = True
    if os.name != "nt":
        return None
    try:
        fn = ctypes.WinDLL("shlwapi").StrFormatByteSizeEx  # type: ignore[attr-defined]  # private instance
        fn.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_wchar_p, ctypes.c_uint]
        fn.restype = ctypes.c_long
        _strformat_fn = fn
    except (AttributeError, OSError):
        _strformat_fn = None
    return _strformat_fn


def format_byte_size_fallback(num_bytes: int) -> str:
    """Portable Explorer-like byte formatting used on Linux/macOS (binary units, 3 significant digits)."""
    if num_bytes < 1024:
        return f"{num_bytes:,} bytes"
    units = ("KB", "MB", "GB", "TB", "PB", "EB")
    value = float(num_bytes)
    unit = units[0]
    for unit in units:
        value /= 1024.0
        if value < 1024.0:
            break
    # Explorer shows three significant digits (e.g. 1.21 MB, 12.1 MB, 121 MB).
    if value >= 100:
        return f"{value:,.0f} {unit}"
    if value >= 10:
        return f"{value:,.1f} {unit}"
    return f"{value:,.2f} {unit}"


def format_byte_size(num_bytes: int) -> str:
    """
    Formats a byte count into a natural, human-readable string.
    On Windows it uses the native Shlwapi.dll StrFormatByteSizeEx API
    (SFBS_FLAGS_ROUND_TO_NEAREST_DISPLAYED_DIGIT); elsewhere a clean fallback is used.
    """
    num_bytes = int(num_bytes)
    if num_bytes < 0:
        raise ValueError("num_bytes must be a non-negative integer.")

    fn = _get_strformatbytesizeex()
    if fn is not None:
        try:
            buf = ctypes.create_unicode_buffer(64)
            hr = fn(num_bytes, SFBS_FLAGS_ROUND_TO_NEAREST_DISPLAYED_DIGIT, buf, len(buf))
            if hr == 0 and buf.value:
                return buf.value
        except OSError:
            pass
    return format_byte_size_fallback(num_bytes)


def format_eta(seconds: float) -> str:
    """Formats seconds into an HH:MM:SS string ('--:--:--' when unknown)."""
    if seconds is None or seconds < 0 or not math.isfinite(seconds):
        return "--:--:--"
    total_sec = int(seconds)
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_percent(done: int | float, total: int | float) -> str:
    """
    Formats progress as a percentage with two decimals ('42.57%'), without padding.
    Exactly '0%' when nothing is done and '100%' only when everything is done
    (99.999% never rounds up to a misleading '100.00%').
    """
    if total <= 0 or done <= 0:
        return "0%"
    if done >= total:
        return "100%"
    pct = (done / total) * 100.0
    return f"{min(pct, 99.99):.2f}%"


def format_counter(done: int, total: int, aligned: bool = False) -> str:
    """
    Formats a progress counter consistently: '[10,648 / 12,941]'. With 'aligned', the current value is
    right-aligned to the width of the total ('[    1 / 12,941]'), so consecutive log lines stay in columns.
    """
    total_text = format_int(total)
    done_text = format_int(done)
    if aligned:
        done_text = done_text.rjust(len(total_text))
    return f"[{done_text} / {total_text}]"


# ==============================================================================
# SENTENCE LINE BREAKS (tooltips, help texts, message boxes)
# ==============================================================================
SENTENCE_BREAK_MIN_LENGTH = 90
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[ \t]+(?=[\"'(\[A-Z0-9¿¡])")
_NOT_SENTENCE_ENDS = ("e.g.", "i.e.", "vs.", "etc.", "approx.")


def sentence_lines(text: str, min_length: int = SENTENCE_BREAK_MIN_LENGTH) -> str:
    """
    Puts each sentence of a long paragraph on its own line. Lines are only ever broken AFTER the period that
    ends a sentence, never in the middle of one, and only in paragraphs longer than 'min_length' characters.
    Existing line breaks are kept. Rich text (starting with '<') is returned unchanged.
    """
    if not text or text.lstrip().startswith("<"):
        return text
    lines: list[str] = []
    for paragraph in text.split("\n"):
        if len(paragraph) <= min_length:
            lines.append(paragraph)
            continue
        merged: list[str] = []
        for piece in _SENTENCE_SPLIT.split(paragraph):
            if merged and merged[-1].lower().endswith(_NOT_SENTENCE_ENDS):
                merged[-1] += " " + piece
            else:
                merged.append(piece)
        lines.extend(merged)
    return "\n".join(lines)


def single_line(text: str) -> str:
    """Joins a multi-line text into one line (activity log entries are always single-line)."""
    return re.sub(r"[ \t]*\r?\n\s*", " ", text).strip() if "\n" in text else text
