"""Audio file discovery with extension filters, excluded folder names and live progress callbacks."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable


class ScanCancelled(Exception):
    """Raised when a scan is cancelled by the user."""


@dataclass
class ScanStats:
    folders_scanned: int = 0
    entries_inspected: int = 0
    audio_found: int = 0
    elapsed_sec: float = 0.0
    excluded_folders_skipped: int = 0


@dataclass
class ScanResult:
    files: list[Path] = field(default_factory=list)
    stats: ScanStats = field(default_factory=ScanStats)


ProgressFn = Callable[[ScanStats, str], None]


def scan_audio_files(
    root_dir: Path,
    extensions: Iterable[str],
    recursive: bool = True,
    excluded_folder_names: Iterable[str] = (),
    progress: ProgressFn | None = None,
    should_stop: Callable[[], bool] | None = None,
    progress_interval_sec: float = 0.2,
) -> ScanResult:
    """
    Scans root_dir for audio files whose extension is in `extensions` (case-insensitive).
    Subfolders whose NAME matches any entry in `excluded_folder_names` (case-insensitive)
    are pruned from a recursive scan. Returns a sorted, de-duplicated list of absolute paths built from
    root_dir (so a Windows long-path root, '\\\\?\\C:\\...', gives long-path files without converting each one).
    Files are not resolved one by one: on Windows that opens every file, which is slow on large libraries.
    """
    root_dir = Path(os.path.abspath(str(root_dir)))
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Music folder does not exist: {root_dir}")
    exts = {e.lower() for e in extensions}
    if not exts:
        raise ValueError("No audio file extensions are enabled.")
    excluded = {n.strip().lower() for n in excluded_folder_names if n and n.strip()}

    stats = ScanStats()
    files: list[Path] = []
    start = time.perf_counter()
    last_report = 0.0

    def report(label: str, force: bool = False) -> None:
        nonlocal last_report
        if progress is None:
            return
        now = time.perf_counter()
        if force or now - last_report >= progress_interval_sec:
            stats.audio_found = len(files)
            stats.elapsed_sec = now - start
            progress(stats, label)
            last_report = now

    def check_stop() -> None:
        if should_stop is not None and should_stop():
            raise ScanCancelled("Scan cancelled by user.")

    if recursive:
        for current_root, dirnames, filenames in os.walk(str(root_dir)):
            check_stop()
            if excluded:
                kept = [d for d in dirnames if d.lower() not in excluded]
                stats.excluded_folders_skipped += len(dirnames) - len(kept)
                dirnames[:] = kept
            dirnames.sort()
            stats.folders_scanned += 1
            root_path = Path(current_root)
            for name in filenames:
                stats.entries_inspected += 1
                if os.path.splitext(name)[1].lower() in exts:
                    files.append(root_path / name)
            report(os.path.relpath(current_root, str(root_dir)))
    else:
        stats.folders_scanned = 1
        with os.scandir(str(root_dir)) as entries:
            for entry in entries:
                check_stop()
                if not entry.is_file():
                    continue
                stats.entries_inspected += 1
                if os.path.splitext(entry.name)[1].lower() in exts:
                    files.append(Path(entry.path))
                report(root_dir.name)

    unique = sorted(set(files))
    stats.audio_found = len(unique)
    stats.elapsed_sec = time.perf_counter() - start
    if progress is not None:
        progress(stats, "done")
    return ScanResult(unique, stats)
