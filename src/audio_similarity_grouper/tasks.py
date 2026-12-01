"""
UI-agnostic long-running jobs (scan, analyze, Auto-K, group/output, statistics, prune, re-key).
They report through a TaskContext and honour pause/stop requests via TaskControl, so they can run inside a
Qt worker thread or be tested directly with pytest.
"""

from __future__ import annotations

import queue
import sqlite3
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from . import cache_db
from .audio import InferenceService, SilentTrackError, load_and_normalize_audio
from .cache_db import AudioParams, AutoBackupPolicy
from .clustering import (AutoKResult, RankedK, build_candidates, evaluate_k_range, fit_kmeans,
                         normalize_feature_matrix, rank_auto_k)
from .formatting import format_byte_size, format_counter, format_eta, format_int, format_percent
from .naming import (HASH_ALGORITHM_NAMES, HASH_KEY_MODES, KEY_MODE_LABELS, KeyResolution, hash_file,
                     make_key_function, resolve_audio_cache_keys)
from .output import (ClusterAssignment, TransferOutcome, check_disk_space, clean_folder, resolve_output_run_dir,
                     total_size, transfer_file, write_m3u8_playlists)
from .paths import display_path, display_text, io_path
from .platform_utils import FolderLock, detect_ffmpeg, process_memory
from .scanner import ScanStats, scan_audio_files
from .settings import AppSettings, parse_excluded_folders

# Log levels understood by the GUI log widget.
INFO, OK, WARN, ERROR, DEBUG = "info", "ok", "warn", "error", "debug"

# Progress phases (shown verbatim in the UI; the GUI maps each one to a unit such as "files").
PHASE_SCAN = "Scanning the input folder for audio files"
PHASE_HASH = "Computing file content hashes"
PHASE_MODEL = "Loading the YAMNet model"
PHASE_EXTRACT = "Extracting acoustic fingerprints from audio files"
PHASE_AUTOK = "Evaluating folder counts (Auto-K)"
PHASE_CLUSTER = "Grouping files by acoustic similarity (K-Means)"
PHASE_COPY = "Copying files into cluster folders"
PHASE_MOVE = "Moving files into cluster folders"
PHASE_M3U8 = "Writing M3U8 playlists"
PHASE_REKEY = "Converting database keys"
PHASE_UNITS = {PHASE_HASH: "files", PHASE_EXTRACT: "files", PHASE_AUTOK: "folder counts", PHASE_COPY: "files",
               PHASE_MOVE: "files", PHASE_M3U8: "playlists", PHASE_REKEY: "files", PHASE_SCAN: "audio files found"}


class TaskCancelled(Exception):
    """Raised when the user cancels a task at a safe point."""


class InsufficientDiskSpaceError(RuntimeError):
    def __init__(self, required: int, free: int, target: Path):
        self.required, self.free, self.target = required, free, target
        super().__init__(
            f"There is not enough free disk space in:\n{target}\n\n"
            f"Required: {format_byte_size(required)}\nAvailable: {format_byte_size(free)}"
        )


# ==============================================================================
# CONTROL & CONTEXT
# ==============================================================================
class TaskControl:
    """Thread-safe pause/resume/stop flags shared between the UI and a worker."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._running = threading.Event()
        self._running.set()

    def stop(self) -> None:
        self._stop.set()
        self._running.set()  # Wake a paused worker so it can observe the stop request.

    def pause(self) -> None:
        if not self._stop.is_set():
            self._running.clear()

    def resume(self) -> None:
        self._running.set()

    def toggle_pause(self) -> bool:
        """Toggles pause; returns True if now paused."""
        if self.is_paused:
            self.resume()
            return False
        self.pause()
        return True

    @property
    def is_paused(self) -> bool:
        return not self._running.is_set()

    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    def checkpoint(self) -> bool:
        """Blocks while paused. Returns True to continue, False if a stop was requested."""
        while not self._running.wait(0.2):
            if self._stop.is_set():
                return False
        return not self._stop.is_set()


@dataclass
class TaskContext:
    control: TaskControl = field(default_factory=TaskControl)
    log: Callable[[str, str], None] = lambda level, msg: None
    progress: Callable[[str, int, int], None] = lambda phase, done, total: None
    status: Callable[[str], None] = lambda text: None
    backup_done: Callable[[str], None] = lambda path: None

    def __post_init__(self) -> None:
        # Paths in messages are always shown in their standard form (never '\\?\C:\...').
        raw_log = self.log
        self.log = lambda level, msg: raw_log(level, display_text(msg))

    def phase(self, name: str, done: int = 0, total: int = 0) -> None:
        self.status(f"{name}...")
        self.progress(name, done, total)


@dataclass
class Issue:
    kind: str
    path: str
    reason: str

    def __post_init__(self) -> None:
        self.path = display_path(self.path)
        self.reason = display_text(self.reason)


# ==============================================================================
# REQUEST / RESULT TYPES
# ==============================================================================
@dataclass
class ScanOutcome:
    files: list[Path]
    resolution: KeyResolution
    stats: ScanStats
    issues: list[Issue] = field(default_factory=list)
    key_mode: str = ""


@dataclass
class AnalyzeOutcome:
    already_cached: int = 0
    pending: int = 0
    succeeded: int = 0
    failed: int = 0
    completed: bool = True
    engine: str = ""


@dataclass
class AutoKOutcome:
    results: list[AutoKResult]
    ranked: list[RankedK]
    elbow_k: int | None
    best_k: int
    completed: bool = True


@dataclass
class GroupOutcome:
    assignment: ClusterAssignment
    mode: str
    run_dir: Path | None = None
    copied: int = 0
    moved: int = 0
    overwritten: int = 0
    skipped_existing: int = 0
    playlists: list[Path] = field(default_factory=list)
    completed: bool = True


@dataclass
class RekeyOutcome:
    renamed: int = 0
    conflicts: int = 0
    unmatched_rows: int = 0
    old_mode: str = ""
    new_mode: str = ""


@dataclass
class TaskRequest:
    kind: str  # 'analyze' | 'autok' | 'group' | 'stats' | 'prune_scan' | 'rekey'
    settings: AppSettings
    scan: ScanOutcome | None = None
    k: int | None = None
    output_mode: str | None = None
    assignment: ClusterAssignment | None = None
    run_dir: Path | None = None
    clean_run_dir: bool = False
    old_key_mode: str | None = None


@dataclass
class TaskResult:
    kind: str
    scan: ScanOutcome | None = None
    analyze: AnalyzeOutcome | None = None
    autok: AutoKOutcome | None = None
    group: GroupOutcome | None = None
    rekey: RekeyOutcome | None = None
    stats: dict | None = None
    orphan_keys: list[str] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    cancelled: bool = False
    last_backup: str | None = None
    peak_private_bytes: int = 0
    peak_working_set: int = 0


EmbedderFactory = Callable[[str], object]
DecoderFn = Callable[[Path, AudioParams], object]


def progress_line(done: int, total: int, text: str) -> str:
    """Consistent, column-aligned log line: '[   648 / 12,941] (5.01%) <text>'."""
    return f"{format_counter(done, total, aligned=True)} ({format_percent(done, total)}) {text}"


# ==============================================================================
# KEYS
# ==============================================================================
def compute_keys(ctx: TaskContext, files: list[Path], mode: str, conn: sqlite3.Connection | None) -> dict[Path, str]:
    """Computes base keys for every file; content hashes are cached in the database by (path, size, mtime)."""
    if mode not in HASH_KEY_MODES:
        key_of = make_key_function(mode)
        return {fp: key_of(fp) for fp in files}
    cache = cache_db.load_hash_cache(conn, mode) if conn is not None else {}
    keys: dict[Path, str] = {}
    new_rows: list[tuple[str, int, int, str]] = []
    to_hash: list[tuple[Path, int, int]] = []
    for fp in files:
        try:
            st = fp.stat()
        except OSError:
            continue
        cached = cache.get(display_path(fp))  # Stored in the standard form.
        if cached and cached[0] == st.st_size and cached[1] == st.st_mtime_ns:
            keys[fp] = cached[2]
        else:
            to_hash.append((fp, st.st_size, st.st_mtime_ns))
    if to_hash:
        ctx.log(INFO, f"[HASH] Computing {HASH_ALGORITHM_NAMES[mode]} for {format_int(len(to_hash))} "
                      f"file(s) ({format_int(len(keys))} already known)...")
        ctx.phase(PHASE_HASH, 0, len(to_hash))
        for i, (fp, size, mtime) in enumerate(to_hash, start=1):
            if not ctx.control.checkpoint():
                raise TaskCancelled("Hashing cancelled by user.")
            try:
                digest = hash_file(fp, mode, should_continue=lambda: not ctx.control.stop_requested)
            except InterruptedError as ex:
                raise TaskCancelled(str(ex)) from ex
            except OSError as ex:
                ctx.log(WARN, progress_line(i, len(to_hash), f"HASH FAILED: {fp} | Reason: {ex}"))
                continue
            keys[fp] = digest
            new_rows.append((display_path(fp), size, mtime, digest))
            if conn is not None and len(new_rows) >= 200:
                cache_db.store_hashes(conn, mode, new_rows)
                new_rows.clear()
            ctx.progress(PHASE_HASH, i, len(to_hash))
        if conn is not None and new_rows:
            cache_db.store_hashes(conn, mode, new_rows)
    return keys


# ==============================================================================
# SCAN
# ==============================================================================
def scan_and_resolve(ctx: TaskContext, s: AppSettings, conn: sqlite3.Connection | None = None,
                     key_mode: str | None = None) -> ScanOutcome:
    root = io_path(s.input_dir)  # Extended once: every file found below inherits the long-path form.
    exts = s.active_extensions
    excluded = parse_excluded_folders(s.excluded_folders)
    key_mode = key_mode or s.cache_key_mode
    mode_label = "including subfolders" if s.recursive_scan else "top level only"
    ctx.phase(PHASE_SCAN)
    ctx.log(INFO, f"[SCAN] Scanning audio files ({mode_label}) in: {root}")
    ctx.log(DEBUG, f"[SCAN] Extensions: {', '.join(sorted(exts))}"
                   + (f" | Excluded folders: {', '.join(excluded)}" if excluded else ""))

    def on_progress(st: ScanStats, label: str) -> None:
        ctx.progress(PHASE_SCAN, st.audio_found, 0)

    result = scan_audio_files(root, exts, s.recursive_scan, excluded, on_progress,
                              should_stop=lambda: not ctx.control.checkpoint())
    st = result.stats
    ctx.log(OK, f"[SCAN] Done in {st.elapsed_sec:,.2f} seconds | Folders: {format_int(st.folders_scanned)} | "
                f"Files inspected: {format_int(st.entries_inspected)} | Audio files: {format_int(st.audio_found)}"
                + (f" | Excluded subfolders skipped: {format_int(st.excluded_folders_skipped)}"
                   if st.excluded_folders_skipped else ""))

    keys = compute_keys(ctx, result.files, key_mode, conn)
    files = [fp for fp in result.files if fp in keys]
    resolution = resolve_audio_cache_keys(files, s.db_collision_policy, key_function=keys.__getitem__,
                                          shared_keys=key_mode in HASH_KEY_MODES)
    issues: list[Issue] = []
    if resolution.collision_groups:
        ctx.log(WARN, f"[KEYS] {format_int(len(resolution.collision_groups))} database key collision group(s) "
                      f"({format_int(resolution.colliding_file_count)} files) | Policy: {s.db_collision_policy} | "
                      f"Skipped: {format_int(len(resolution.skipped))}")
        for idx, (key, paths) in enumerate(sorted(resolution.collision_groups.items()), start=1):
            if idx <= 10:
                ctx.log(WARN, f"    Collision #{format_int(idx)} [{key}]:")
                for p in paths[:3]:
                    ctx.log(WARN, f"        {p}")
                if len(paths) > 3:
                    ctx.log(WARN, f"        ... and {format_int(len(paths) - 3)} more")
            for p in paths:
                issues.append(Issue("Collision", str(p), f"Key '{key}' is shared by {format_int(len(paths))} files"))
        if len(resolution.collision_groups) > 10:
            ctx.log(WARN, f"    ... and {format_int(len(resolution.collision_groups) - 10)} more collision group(s).")
        for p in resolution.skipped:
            issues.append(Issue("Skipped (key collision)", str(p),
                                "Skipped so it never overwrites another file's fingerprint"))
    return ScanOutcome(result.files, resolution, st, issues, key_mode)


# ==============================================================================
# ANALYZE
# ==============================================================================
def analyze(
    ctx: TaskContext,
    s: AppSettings,
    conn: sqlite3.Connection,
    scan: ScanOutcome,
    embedder_factory: EmbedderFactory | None = None,
    decoder: DecoderFn | None = None,
    auto_backup: AutoBackupPolicy | None = None,
    issues: list[Issue] | None = None,
) -> AnalyzeOutcome:
    params = AudioParams.from_settings(s)
    issues = issues if issues is not None else []
    cached_meta = cache_db.get_cached_metadata(conn)
    expected = params.row_signature
    pending, queued = [], set()
    for fp, key in scan.resolution.entries:
        if cached_meta.get(key) != expected and key not in queued:  # Identical copies: analyzed once.
            pending.append((fp, key))
            queued.add(key)
    unique_keys = len({key for _, key in scan.resolution.entries})
    outcome = AnalyzeOutcome(already_cached=unique_keys - len(pending), pending=len(pending))
    ctx.log(INFO, f"[DATABASE] Already analyzed: {format_int(outcome.already_cached)} | Pending: "
                  f"{format_int(outcome.pending)} | Skipped (key collisions): {format_int(len(scan.resolution.skipped))}")
    if not pending:
        ctx.log(OK, "[ANALYZE] Every file is already analyzed. Nothing to do.")
        return outcome

    ctx.phase(PHASE_MODEL)
    if embedder_factory is not None:
        embedder = embedder_factory(s.model_id)
        embedder.load()
        outcome.engine = type(embedder).__name__
    else:
        ctx.log(INFO, f"[MODEL] Loading YAMNet ({s.model_id})...")
        embedder = InferenceService.acquire(s.inference_engine, s.model_id, s.reserve_inference_memory)
        outcome.engine = embedder.engine_name
        ctx.log(OK, f"[MODEL] Inference engine: {outcome.engine}")
    if decoder is None:
        ffmpeg_exe = detect_ffmpeg(s.ffmpeg_path)
        decoder = lambda fp, p: load_and_normalize_audio(fp, p, ffmpeg_exe)  # noqa: E731
    workers_count = max(1, int(s.decode_workers))
    ctx.log(INFO, f"[ANALYZE] Extracting fingerprints ({params.short_label()}, "
                  f"{format_int(workers_count)} decode worker(s)).")
    ctx.phase(PHASE_EXTRACT, 0, len(pending))

    control = ctx.control
    pending_iter = iter(pending)
    iter_lock = threading.Lock()
    result_queue: queue.Queue = queue.Queue(maxsize=max(2, workers_count * 2))
    stop_event = threading.Event()

    def decoder_worker() -> None:
        while not stop_event.is_set():
            if not control.checkpoint():
                break
            with iter_lock:
                item = next(pending_iter, None)
            if item is None:
                break
            fp, key = item
            try:
                payload = (fp, key, decoder(fp, params), None, None)
            except SilentTrackError as ex:
                payload = (fp, key, None, "Silent", str(ex))
            except Exception as ex:  # noqa: BLE001 - every decode failure is reported, never fatal
                payload = (fp, key, None, "Failed (decode)", f"{type(ex).__name__}: {ex}")
            while not stop_event.is_set():
                try:
                    result_queue.put(payload, timeout=0.3)
                    break
                except queue.Full:
                    continue

    threads = [threading.Thread(target=decoder_worker, daemon=True, name=f"decoder-{i}") for i in range(workers_count)]
    for t in threads:
        t.start()

    total = len(pending)
    processed = uncommitted = 0
    start = time.perf_counter()
    db_path = s.effective_cache_db_path

    def commit_now() -> None:
        nonlocal uncommitted
        if uncommitted <= 0:
            return
        conn.commit()
        if auto_backup is not None:
            auto_backup.register_tracks(uncommitted)
            try:
                path = auto_backup.maybe_backup(db_path, conn)
                if path is not None:
                    ctx.log(OK, f"[BACKUP] Automatic backup created: {path}")
                    ctx.backup_done(str(path))
            except (OSError, sqlite3.Error) as ex:
                ctx.log(ERROR, f"[BACKUP] Automatic backup failed: {ex}")
        uncommitted = 0

    try:
        while processed < total:
            if not control.checkpoint():
                outcome.completed = False
                ctx.log(WARN, "[STOP] Stop requested. Saving progress and stopping the decoders...")
                break
            try:
                fp, key, waveform, err_kind, err = result_queue.get(timeout=0.3)
            except queue.Empty:
                if not any(t.is_alive() for t in threads) and result_queue.empty():
                    break
                continue
            processed += 1
            if err_kind is not None:
                outcome.failed += 1
                issues.append(Issue(err_kind, str(fp), err))
                ctx.log(WARN, progress_line(processed, total, f"SKIPPED: {fp} | Reason: {err}"))
            else:
                try:
                    emb = embedder.embed(waveform)
                    cache_db.upsert_embedding(conn, key, params, emb.tobytes())
                    uncommitted += 1
                    outcome.succeeded += 1
                    ctx.log(OK, progress_line(processed, total, f"OK: {fp}"))
                    if uncommitted >= max(1, int(s.commit_batch_size)):
                        commit_now()
                except Exception as ex:  # noqa: BLE001
                    outcome.failed += 1
                    issues.append(Issue("Failed (inference)", str(fp), f"{type(ex).__name__}: {ex}"))
                    ctx.log(ERROR, progress_line(processed, total, f"INFERENCE ERROR: {fp} | Reason: {ex}"))
            ctx.progress(PHASE_EXTRACT, processed, total)
    finally:
        stop_event.set()
        commit_now()  # Also when stopped, paused-then-cancelled or failed: nothing analyzed is ever lost.
        for t in threads:
            t.join(timeout=5.0)
    if not outcome.completed:
        ctx.log(OK, f"[DATABASE] Progress saved: {format_int(outcome.succeeded)} new fingerprint(s) written to the "
                    "database before stopping.")

    level = OK if outcome.failed == 0 else WARN
    ctx.log(level, f"[ANALYZE] Finished in {format_eta(time.perf_counter() - start)} | Newly analyzed: "
                   f"{format_int(outcome.succeeded)} | Failed or silent: {format_int(outcome.failed)}")
    return outcome


# ==============================================================================
# MATRIX / AUTO-K / GROUP
# ==============================================================================
def load_feature_matrix(conn: sqlite3.Connection, s: AppSettings, scan: ScanOutcome, issues: list[Issue] | None = None):
    """Returns (valid_files, X float32) for scanned files whose fingerprint matches the current audio settings."""
    import numpy as np

    params = AudioParams.from_settings(s)
    # Only the files of the current input folder are grouped, even if the database holds other folders too.
    blobs = cache_db.load_embeddings_for_keys(conn, params, {key for _, key in scan.resolution.entries})
    valid_files: list[Path] = []
    rows = []
    for fp, key in scan.resolution.entries:
        blob = blobs.get(key)
        if blob is not None:
            valid_files.append(fp)
            rows.append(np.frombuffer(blob, dtype=np.float32))
        elif issues is not None:
            issues.append(Issue("Not analyzed", str(fp), "No fingerprint in the database yet (run 'Analyze Files')"))
    del blobs
    X = np.vstack(rows) if rows else np.empty((0, 0), dtype=np.float32)
    return valid_files, X


def auto_k(ctx: TaskContext, s: AppSettings, conn: sqlite3.Connection, scan: ScanOutcome) -> AutoKOutcome:
    valid_files, X = load_feature_matrix(conn, s, scan)
    ctx.log(INFO, f"[AUTO-K] {format_int(len(valid_files))} analyzed file(s) out of "
                  f"{format_int(len(scan.files))} in the input folder.")
    if len(valid_files) < 3:
        raise RuntimeError(f"Only {format_int(len(valid_files))} analyzed file(s) are available; "
                           "Auto-K needs at least 3.\nRun 'Analyze Files' first.")
    candidates = build_candidates(s.autok_min, s.autok_max, s.autok_step, len(valid_files))
    X_scaled, norm_label = normalize_feature_matrix(X, s.normalization)
    del X
    ctx.log(INFO, f"[AUTO-K] Feature normalization: {norm_label}")
    engine_label = (f"Full K-Means ({format_int(s.autok_n_init)} initializations per folder count)"
                    if s.autok_engine == "full"
                    else f"Mini-Batch K-Means (batch size {format_int(min(s.autok_batch_size, len(valid_files)))})")
    exact = s.autok_sample_size == 0 or s.autok_sample_size >= len(valid_files)
    sil_label = (f"exact, all {format_int(len(valid_files))} files" if exact
                 else f"random sample of {format_int(s.autok_sample_size)} files")
    ctx.log(INFO, f"[AUTO-K] Evaluating {format_int(len(candidates))} folder count(s) "
                  f"({format_int(candidates[0])} to {format_int(candidates[-1])}, step {format_int(s.autok_step)}) | "
                  f"Engine: {engine_label} | Silhouette score: {sil_label}")
    ctx.phase(PHASE_AUTOK, 0, len(candidates))
    t_start = time.perf_counter()

    k_width = len(format_int(max(candidates)))

    def on_result(idx: int, count: int, r: AutoKResult) -> None:
        bar = "#" * max(0, min(20, int(round(max(0.0, r.silhouette) * 80))))
        k_text = format_int(r.k).rjust(k_width)
        ctx.log(INFO, progress_line(idx, count, f"K = {k_text} folders | Silhouette = {r.silhouette:+.4f} "
                                                f"{bar:<20} | {r.seconds:,.2f} seconds"))
        ctx.progress(PHASE_AUTOK, idx, count)

    results = evaluate_k_range(X_scaled, candidates, s.autok_engine, s.autok_n_init, s.autok_batch_size,
                               s.autok_sample_size, should_continue=ctx.control.checkpoint, on_result=on_result)
    ranked, elbow = rank_auto_k(results)
    completed = len(results) == len(candidates)
    if not completed:
        ctx.log(WARN, "[AUTO-K] Interrupted by the user; showing the folder counts evaluated so far.")
    ctx.log(OK, f"[AUTO-K] Best number of folders: K = {format_int(ranked[0].k)} (Silhouette {ranked[0].silhouette:+.4f})"
                + (f" | Elbow point: K = {format_int(elbow)}" if elbow is not None else "")
                + f" | Finished in {format_eta(time.perf_counter() - t_start)}")
    return AutoKOutcome(results, ranked, elbow, ranked[0].k, completed)


def group(ctx: TaskContext, req: TaskRequest, conn: sqlite3.Connection, scan: ScanOutcome,
          issues: list[Issue]) -> GroupOutcome:
    s = req.settings
    mode = req.output_mode or s.output_mode
    assignment = req.assignment
    if assignment is None:
        k = int(req.k or s.fixed_k)
        valid_files, X = load_feature_matrix(conn, s, scan, issues)
        ctx.log(INFO, f"[GROUP] {format_int(len(valid_files))} analyzed file(s) out of "
                      f"{format_int(len(scan.files))} in the input folder.")
        if len(valid_files) < k:
            raise RuntimeError(f"Only {format_int(len(valid_files))} analyzed file(s) are available, "
                               f"so they cannot be split into {format_int(k)} folders.\nRun 'Analyze Files' first.")
        X_scaled, norm_label = normalize_feature_matrix(X, s.normalization)
        del X
        ctx.phase(PHASE_CLUSTER)
        ctx.log(INFO, f"[GROUP] Feature normalization: {norm_label}")
        ctx.log(INFO, f"[GROUP] Running K-Means into {format_int(k)} folders (10 initializations)... please wait.")
        t0 = time.perf_counter()
        labels, distances = fit_kmeans(X_scaled, k)
        ctx.log(OK, f"[GROUP] K-Means finished in {time.perf_counter() - t0:,.2f} seconds.")
        assignment = ClusterAssignment.from_labels(valid_files, labels, k, s.cluster_prefix, distances)
        del distances

    out = GroupOutcome(assignment=assignment, mode=mode)
    if mode == "preview":
        ctx.log(OK, f"[PREVIEW] Dry-run finished: {format_int(assignment.total_files)} file(s) in "
                    f"{format_int(assignment.k)} folder(s). Nothing was written to disk.")
        return out

    output_dir = io_path(s.output_dir)  # Extended once: every destination built from it inherits the form.
    run_dir = io_path(req.run_dir) if req.run_dir else resolve_output_run_dir(output_dir, assignment.k,
                                                                              s.output_collision_policy)
    if mode == "copy":
        required = total_size(fp for _, fp in assignment.iter_items())
        ok, free = check_disk_space(required, output_dir)
        ctx.log(INFO, f"[SPACE] Required: {format_byte_size(required)} | Free: {format_byte_size(free)}")
        if not ok:
            raise InsufficientDiskSpaceError(required, free, output_dir)

    if req.clean_run_dir and run_dir.exists():
        ctx.log(WARN, f"[OUTPUT] Cleaning the existing folder: {run_dir}")
        clean_folder(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out.run_dir = Path(display_path(run_dir))  # Results handed to the interface use standard paths.
    with FolderLock(output_dir, run_dir):  # The output folders cannot be deleted while being written.
        if mode == "m3u8":
            ctx.phase(PHASE_M3U8, 0, assignment.k)
            out.playlists = write_m3u8_playlists(run_dir, assignment)
            ctx.progress(PHASE_M3U8, assignment.k, assignment.k)
            ctx.log(OK, f"[M3U8] Wrote {format_int(len(out.playlists))} playlist(s) to: {run_dir}")
            return out

        move = mode == "move"
        phase = PHASE_MOVE if move else PHASE_COPY
        total = assignment.total_files
        ctx.phase(phase, 0, total)
        ctx.log(INFO, f"[{'MOVE' if move else 'COPY'}] {'Moving' if move else 'Copying'} {format_int(total)} file(s) "
                      f"to: {run_dir} | Collision policy: {s.output_collision_policy}")
        new_clusters: dict[str, list[Path]] = {name: [] for name in assignment.clusters}
        done = 0
        for name, fp in assignment.iter_items():
            if not ctx.control.checkpoint():
                out.completed = False
                ctx.log(WARN, f"[STOP] Stopped by the user after {format_int(done)} file(s). "
                              "No partially written files were left behind.")
                break
            done += 1
            try:
                outcome, dst = transfer_file(fp, run_dir / name, move, s.output_collision_policy)
            except OSError as ex:
                issues.append(Issue("Failed (output)", str(fp), f"{type(ex).__name__}: {ex}"))
                ctx.log(ERROR, progress_line(done, total, f"ERROR: {fp} | Reason: {ex}"))
                new_clusters[name].append(fp)
                ctx.progress(phase, done, total)
                continue
            new_clusters[name].append(dst)
            if outcome is TransferOutcome.SKIPPED_EXISTING:
                out.skipped_existing += 1
                issues.append(Issue("Skipped (already exists)", str(fp), f"'{fp.name}' already exists in {name}"))
                ctx.log(WARN, progress_line(done, total, f"SKIPPED (already exists in {name}): {fp}"))
            else:
                if outcome is TransferOutcome.COPIED:
                    out.copied += 1
                elif outcome is TransferOutcome.MOVED:
                    out.moved += 1
                else:
                    out.overwritten += 1
                ctx.log(DEBUG, progress_line(done, total, f"{name}: {dst}"))
            ctx.progress(phase, done, total)
    out.assignment = replace(assignment, clusters=new_clusters) if out.completed else assignment
    ctx.log(OK, f"[DONE] Output folder: {run_dir} | Copied: {format_int(out.copied)} | Moved: "
                f"{format_int(out.moved)} | Overwritten: {format_int(out.overwritten)} | "
                f"Skipped (already existed): {format_int(out.skipped_existing)}")
    return out


def compute_stats(s: AppSettings, conn: sqlite3.Connection, scan: ScanOutcome) -> dict:
    params = AudioParams.from_settings(s)
    meta = cache_db.get_cached_metadata(conn)
    expected = params.row_signature
    valid_keys = {key for _, key in scan.resolution.entries}  # Identical copies share one key (hash modes).
    ready = sum(1 for key in valid_keys if meta.get(key) == expected)
    orphans = sum(1 for k in meta if k not in valid_keys)
    rows, size = cache_db.get_db_summary(s.effective_cache_db_path)
    return {
        "db_path": str(s.effective_cache_db_path), "config_path": str(s.effective_cache_config_path),
        "key_mode": KEY_MODE_LABELS.get(scan.key_mode, scan.key_mode),
        "db_rows": len(meta), "db_size": size, "files_in_folder": len(scan.files),
        "unique_tracks": len(valid_keys), "collision_groups": len(scan.resolution.collision_groups),
        "skipped_collisions": len(scan.resolution.skipped), "ready": ready,
        "pending": len(valid_keys) - ready, "orphans": orphans,
    }


def rekey(ctx: TaskContext, s: AppSettings, conn: sqlite3.Connection, old_mode: str) -> tuple[RekeyOutcome, ScanOutcome]:
    """Converts existing fingerprints from old_mode keys to the current key mode (no audio re-analysis)."""
    ctx.log(INFO, f"[KEYS] Converting database keys from '{KEY_MODE_LABELS.get(old_mode, old_mode)}' to "
                  f"'{KEY_MODE_LABELS[s.cache_key_mode]}'.")
    old_scan = scan_and_resolve(ctx, s, conn, key_mode=old_mode)
    new_keys = compute_keys(ctx, old_scan.files, s.cache_key_mode, conn)
    new_res = resolve_audio_cache_keys([fp for fp in old_scan.files if fp in new_keys], s.db_collision_policy,
                                       key_function=new_keys.__getitem__,
                                       shared_keys=s.cache_key_mode in HASH_KEY_MODES)
    new_by_file = dict(new_res.entries)
    mapping = {old_key: new_by_file[fp] for fp, old_key in old_scan.resolution.entries if fp in new_by_file}
    ctx.phase(PHASE_REKEY, 0, len(mapping))
    renamed, conflicts = cache_db.rekey_embeddings(conn, mapping)
    ctx.progress(PHASE_REKEY, len(mapping), len(mapping))
    remaining_old = {k for (k,) in conn.execute("SELECT file_name FROM embeddings;")} - set(new_by_file.values())
    params = AudioParams.from_settings(s)
    cache_db.save_cache_config(s.effective_cache_config_path, params.consistency_config())
    outcome = RekeyOutcome(renamed, conflicts, len(remaining_old), old_mode, s.cache_key_mode)
    ctx.log(OK, f"[KEYS] Converted {format_int(renamed)} fingerprint key(s). Conflicts: {format_int(conflicts)}. "
                f"Entries not found in the input folder: {format_int(len(remaining_old))} "
                "(use 'Database > Prune Missing Files' to remove them if they are no longer needed).")
    new_scan = ScanOutcome(old_scan.files, new_res, old_scan.stats, [], s.cache_key_mode)
    return outcome, new_scan


# ==============================================================================
# ENTRY POINT
# ==============================================================================
class _MemorySampler:
    """Samples the process memory every 0.5 s while a task runs (reported at the end of the task)."""

    def __init__(self) -> None:
        self.peak_private = self.peak_ws = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="memory-sampler")

    def _run(self) -> None:
        while not self._stop.is_set():
            priv, ws = process_memory()
            self.peak_private, self.peak_ws = max(self.peak_private, priv), max(self.peak_ws, ws)
            self._stop.wait(0.5)

    def __enter__(self) -> "_MemorySampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


def execute_task(
    ctx: TaskContext,
    req: TaskRequest,
    embedder_factory: EmbedderFactory | None = None,
    decoder: DecoderFn | None = None,
) -> TaskResult:
    """
    Runs one task end to end. The SQLite connection is ALWAYS committed, WAL-checkpointed (TRUNCATE) and
    closed in 'finally', even when the user stops the task. The input folder is locked against deletion.
    """
    s = req.settings.resolved()  # Relative paths and environment variables -> absolute paths.
    req = replace(req, settings=s)
    result = TaskResult(kind=req.kind)
    conn = cache_db.open_cache_db(s.effective_cache_db_path)
    auto_backup = AutoBackupPolicy.from_settings(s)
    sampler = _MemorySampler()
    try:
        with sampler, FolderLock(io_path(s.input_dir)):
            if req.kind == "rekey":
                result.rekey, result.scan = rekey(ctx, s, conn, req.old_key_mode or "")
                return result
            scan = req.scan
            if scan is None:
                scan = scan_and_resolve(ctx, s, conn)
            result.scan = scan
            result.issues.extend(scan.issues)
            if not scan.files and req.assignment is None:
                ctx.log(WARN, f"[SCAN] No supported audio files were found in: {s.input_dir}")
                return result

            if req.kind == "analyze":
                result.analyze = analyze(ctx, s, conn, scan, embedder_factory, decoder, auto_backup, result.issues)
                result.cancelled = not result.analyze.completed
            elif req.kind == "autok":
                result.autok = auto_k(ctx, s, conn, scan)
                result.cancelled = not result.autok.completed
            elif req.kind == "group":
                result.group = group(ctx, req, conn, scan, result.issues)
                result.cancelled = not result.group.completed
            elif req.kind == "stats":
                result.stats = compute_stats(s, conn, scan)
            elif req.kind == "prune_scan":
                result.orphan_keys = cache_db.find_orphan_keys(conn, (k for _, k in scan.resolution.entries))
            else:
                raise ValueError(f"Unknown task kind: {req.kind!r}")
            if auto_backup.last_backup_path is not None:
                result.last_backup = str(auto_backup.last_backup_path)
            return result
    finally:
        cache_db.close_cache_db(conn)
        result.peak_private_bytes, result.peak_working_set = sampler.peak_private, sampler.peak_ws
        if sampler.peak_private:
            ctx.log(DEBUG, f"[MEMORY] Peak during this task: {format_byte_size(sampler.peak_private)} private | "
                           f"{format_byte_size(sampler.peak_ws)} working set")
