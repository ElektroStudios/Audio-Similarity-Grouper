"""
Cluster output: run-folder resolution ('Clusters_KXX (1)'), atomic copy/move with
collision policies (audio files are NEVER renamed), M3U8 playlists and disk-space checks.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from .paths import display_path
from .settings import OUTPUT_COLLISION_OVERWRITE, OUTPUT_COLLISION_POLICIES, OUTPUT_COLLISION_RENAME

PARTIAL_SUFFIX = ".amg-partial"


class TransferOutcome(Enum):
    COPIED = "copied"
    MOVED = "moved"
    OVERWRITTEN = "overwritten"
    SKIPPED_EXISTING = "skipped_existing"


def _check_policy(policy: str) -> str:
    policy = (policy or "").strip().lower()
    if policy not in OUTPUT_COLLISION_POLICIES:
        raise ValueError(f"Invalid output collision policy: {policy!r}. Allowed: {', '.join(OUTPUT_COLLISION_POLICIES)}.")
    return policy


def run_folder_base_name(num_clusters: int) -> str:
    return f"Clusters_K{num_clusters:02d}"


def next_available_folder(base_output_dir: Path, base_name: str) -> Path:
    """Returns 'base_name (1)', 'base_name (2)'... (Windows Explorer style) for the first free name."""
    counter = 1
    while True:
        candidate = Path(base_output_dir) / f"{base_name} ({counter})"
        if not candidate.exists():
            return candidate
        counter += 1


def resolve_output_run_dir(base_output_dir: Path, num_clusters: int, policy: str) -> Path:
    """
    Resolves the run folder (Clusters_KXX). With the 'rename' policy an existing folder causes the
    FOLDER to be renamed to 'Clusters_KXX (1)', '(2)'... Audio filenames are NEVER renamed.
    """
    policy = _check_policy(policy)
    candidate = Path(base_output_dir) / run_folder_base_name(num_clusters)
    if policy == OUTPUT_COLLISION_RENAME and candidate.exists():
        return next_available_folder(Path(base_output_dir), candidate.name)
    return candidate


def cluster_folder_name(prefix: str, label: int) -> str:
    """Zero-based label -> 'Cluster_01'."""
    return f"{prefix}{label + 1:02d}"


def _atomic_copy(src: Path, dst: Path) -> None:
    """Copies to a temporary sibling then renames, so an interrupted copy never leaves a half file."""
    tmp = dst.with_name(dst.name + PARTIAL_SUFFIX)
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def transfer_file(src: Path, dst_folder: Path, move: bool, policy: str) -> tuple[TransferOutcome, Path]:
    """
    Copies or moves src into dst_folder keeping the EXACT original filename.
    If a same-named file already exists: 'overwrite' replaces it, 'skip'/'rename' skip it.
    """
    policy = _check_policy(policy)
    src, dst_folder = Path(src), Path(dst_folder)
    dst_folder.mkdir(parents=True, exist_ok=True)
    dst = dst_folder / src.name
    existed = dst.exists()
    if existed and policy != OUTPUT_COLLISION_OVERWRITE:
        return TransferOutcome.SKIPPED_EXISTING, dst

    if move:
        try:
            os.replace(src, dst)  # Same volume: atomic rename.
        except OSError:
            _atomic_copy(src, dst)  # Cross-volume: copy safely, then remove the source.
            src.unlink()
        return (TransferOutcome.OVERWRITTEN if existed else TransferOutcome.MOVED), dst

    _atomic_copy(src, dst)
    return (TransferOutcome.OVERWRITTEN if existed else TransferOutcome.COPIED), dst


def clean_folder(folder: Path) -> None:
    """Deletes all contents of folder (used by the 'Clean & Overwrite' choice)."""
    folder = Path(folder)
    if not folder.is_dir():
        return
    for child in folder.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


@dataclass(frozen=True)
class FileFit:
    """How clearly a file belongs to its folder (see clustering.assignment_confidence)."""
    confidence: float  # 0 = exactly between two folders, 1 = on the folder's center.
    runner_up: str     # Name of the closest other folder.


@dataclass
class ClusterAssignment:
    """Mapping of cluster folder name -> member files (stable order)."""
    k: int
    prefix: str
    clusters: dict[str, list[Path]] = field(default_factory=dict)
    # Parallel to 'clusters': fits[name][i] describes clusters[name][i]. Empty when unknown.
    fits: dict[str, list[FileFit]] = field(default_factory=dict)

    @classmethod
    def from_labels(cls, files: list[Path], labels, k: int, prefix: str, distances=None) -> "ClusterAssignment":
        clusters = {cluster_folder_name(prefix, i): [] for i in range(k)}
        for fp, label in zip(files, labels):
            clusters[cluster_folder_name(prefix, int(label))].append(Path(fp))
        fits: dict[str, list[FileFit]] = {}
        if distances is not None:
            from .clustering import assignment_confidence
            confidence, runner_up = assignment_confidence(distances, labels)
            fits = {name: [] for name in clusters}
            for label, conf, other in zip(labels, confidence, runner_up):
                fits[cluster_folder_name(prefix, int(label))].append(
                    FileFit(float(conf), cluster_folder_name(prefix, int(other))))
        return cls(k, prefix, clusters, fits)

    def fit_at(self, name: str, index: int) -> FileFit | None:
        """Fit of the index-th file of a folder, or None when the assignment has no fits."""
        folder_fits = self.fits.get(name)
        return folder_fits[index] if folder_fits and index < len(folder_fits) else None

    @property
    def total_files(self) -> int:
        return sum(len(v) for v in self.clusters.values())

    def iter_items(self):
        for name in sorted(self.clusters):
            for fp in self.clusters[name]:
                yield name, fp


def total_size(files) -> int:
    total = 0
    for fp in files:
        try:
            total += Path(fp).stat().st_size
        except OSError:
            pass
    return total


def existing_ancestor(path: Path) -> Path:
    path = Path(path).absolute()
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def check_disk_space(required_bytes: int, target_dir: Path, margin_bytes: int = 64 * 1024 * 1024) -> tuple[bool, int]:
    """Returns (enough_space, free_bytes) for target_dir (or its nearest existing ancestor)."""
    free = shutil.disk_usage(display_path(existing_ancestor(target_dir))).free
    return free >= required_bytes + margin_bytes, int(free)


def write_m3u8_playlists(run_dir: Path, assignment: ClusterAssignment) -> list[Path]:
    """Writes one UTF-8 extended M3U playlist per cluster (absolute paths); never touches audio files."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in sorted(assignment.clusters):
        target = run_dir / f"{name}.m3u8"
        lines = ["#EXTM3U", f"#PLAYLIST:{name}"]
        for fp in assignment.clusters[name]:
            lines.append(f"#EXTINF:-1,{Path(fp).stem}")
            lines.append(display_path(fp))  # Players do not understand '\\?\' long paths.
        tmp = target.with_name(target.name + PARTIAL_SUFFIX)
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, target)
        written.append(target)
    return written
