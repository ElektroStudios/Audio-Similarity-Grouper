"""End-to-end pipeline tests with a mocked YAMNet/TensorFlow model."""

import sqlite3
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from audio_similarity_grouper import tasks
from audio_similarity_grouper.paths import display_path
from audio_similarity_grouper.cache_db import get_db_summary, list_backups
from audio_similarity_grouper.tasks import (InsufficientDiskSpaceError, TaskContext, TaskControl, TaskRequest,
                                          execute_task)

from conftest import write_track


def run(kind, s, fake_embedder, decoder, ctx=None, **kw):
    ctx = ctx or TaskContext()
    return execute_task(ctx, TaskRequest(kind, s, **kw), fake_embedder, decoder)


def db_keys(s):
    conn = sqlite3.connect(s.effective_cache_db_path)
    try:
        return sorted(r[0] for r in conn.execute("SELECT file_name FROM embeddings"))
    finally:
        conn.close()


def test_analyze_is_resumable_and_reports_failures(settings, fake_embedder, decoder, music_dir):
    write_track(music_dir, "Quiet.mp3", marker=b"SILENT")
    write_track(music_dir, "Broken.mp3", marker=b"CORRUPT")
    r = run("analyze", settings, fake_embedder, decoder)
    assert r.analyze.pending == 26 and r.analyze.succeeded == 24 and r.analyze.failed == 2
    kinds = {i.kind for i in r.issues}
    assert {"Silent", "Failed (decode)"} <= kinds
    assert get_db_summary(settings.effective_cache_db_path)[0] == 24
    r2 = run("analyze", settings, fake_embedder, decoder)
    assert r2.analyze.already_cached == 24 and r2.analyze.pending == 2  # Only failed ones are retried.
    wal = Path(f"{settings.effective_cache_db_path}-wal")
    assert not wal.exists() or wal.stat().st_size == 0  # Connection closed with wal_checkpoint(TRUNCATE).


def test_db_collision_skip_policy_never_overwrites(settings, fake_embedder, decoder, music_dir):
    write_track(music_dir / "X", "Artist 0 – Song 00.ogg", genre=2)  # Collides with 'Artist 0 - Song 00.FLAC'.
    settings = replace(settings, db_collision_policy="skip")
    r = run("analyze", settings, fake_embedder, decoder)
    assert len(r.scan.resolution.collision_groups) == 1
    assert [i.kind for i in r.issues].count("Collision") == 2
    assert [i.kind for i in r.issues].count("Skipped (key collision)") == 1
    assert "artist0-song00" in db_keys(settings) and len(db_keys(settings)) == 24


def test_db_collision_disambiguate_policy(settings, fake_embedder, decoder, music_dir):
    write_track(music_dir / "X", "Artist 0 – Song 00.ogg", genre=2, size_pad=999)
    s = replace(settings, db_collision_policy="disambiguate_size")
    run("analyze", s, fake_embedder, decoder)
    keys = db_keys(s)
    colliding = [k for k in keys if k.startswith("artist0-song00")]
    assert len(colliding) == 2 and all("#" in k for k in colliding)
    assert all("#" not in k for k in keys if k not in colliding)


def test_stop_mid_analysis_saves_progress(settings, fake_embedder, decoder):
    control = TaskControl()
    seen = []

    def log(level, msg):
        if " OK: " in msg:
            seen.append(msg)
            if len(seen) == 7:
                control.stop()

    s = replace(settings, commit_batch_size=1000, decode_workers=1)
    r = run("analyze", s, fake_embedder, decoder, ctx=TaskContext(control=control, log=log))
    assert r.cancelled and not r.analyze.completed
    saved = get_db_summary(s.effective_cache_db_path)[0]
    assert 7 <= saved < 24  # Uncommitted rows were committed on stop.


def test_pause_and_resume(settings, fake_embedder, decoder):
    control = TaskControl()
    control.pause()
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("r", run("analyze", settings, fake_embedder, decoder,
                                                                  ctx=TaskContext(control=control))))
    t.start()
    time.sleep(0.6)
    assert t.is_alive() and control.is_paused  # Blocked while paused.
    control.resume()
    t.join(20)
    assert not t.is_alive() and result["r"].analyze.succeeded == 24


def test_autok_and_group_copy_with_folder_rename(settings, fake_embedder, decoder, music_dir):
    run("analyze", settings, fake_embedder, decoder)
    r = run("autok", settings, fake_embedder, decoder)
    assert r.autok.best_k == 3 and r.autok.ranked[0].notes[0] == "BEST"
    before = sorted(p.name for p in music_dir.rglob("*") if p.is_file())

    g1 = run("group", settings, fake_embedder, decoder, k=3).group
    assert g1.run_dir.name == "Clusters_K03" and g1.copied == 24
    clusters = sorted(p.name for p in g1.run_dir.iterdir())
    assert clusters == ["Cluster_01", "Cluster_02", "Cluster_03"]
    sizes = sorted(len(list((g1.run_dir / c).iterdir())) for c in clusters)
    assert sizes == [8, 8, 8]  # Perfect genre separation.
    copied_names = sorted(p.name for p in g1.run_dir.rglob("*") if p.is_file())
    assert copied_names == sorted(before)  # Audio filenames NEVER renamed.

    g2 = run("group", settings, fake_embedder, decoder, k=3).group
    assert g2.run_dir.name == "Clusters_K03 (1)"
    g3 = run("group", settings, fake_embedder, decoder, k=3).group
    assert g3.run_dir.name == "Clusters_K03 (2)"
    assert sorted(p.name for p in music_dir.rglob("*") if p.is_file()) == before


def test_group_reuse_folder_skip_existing(settings, fake_embedder, decoder):
    run("analyze", settings, fake_embedder, decoder)
    s = replace(settings, output_collision_policy="skip")
    run("group", s, fake_embedder, decoder, k=3)
    r = run("group", s, fake_embedder, decoder, k=3)
    assert r.group.run_dir.name == "Clusters_K03" and r.group.skipped_existing == 24 and r.group.copied == 0
    assert sum(1 for i in r.issues if i.kind == "Skipped (already exists)") == 24


def test_dry_run_preview_writes_nothing(settings, fake_embedder, decoder):
    run("analyze", settings, fake_embedder, decoder)
    r = run("group", settings, fake_embedder, decoder, k=3, output_mode="preview")
    assert r.group.mode == "preview" and r.group.run_dir is None
    assert r.group.assignment.total_files == 24 and len(r.group.assignment.clusters) == 3
    assert not Path(settings.output_dir).exists()


def test_m3u8_export_does_not_duplicate_audio(settings, fake_embedder, decoder):
    run("analyze", settings, fake_embedder, decoder)
    r = run("group", settings, fake_embedder, decoder, k=3, output_mode="m3u8")
    files = sorted(p.name for p in r.group.run_dir.rglob("*") if p.is_file())
    assert files == ["Cluster_01.m3u8", "Cluster_02.m3u8", "Cluster_03.m3u8"]


def test_apply_preview_assignment_then_move(settings, fake_embedder, decoder, music_dir):
    run("analyze", settings, fake_embedder, decoder)
    preview = run("group", settings, fake_embedder, decoder, k=3, output_mode="preview").group.assignment
    r = run("group", settings, fake_embedder, decoder, assignment=preview, output_mode="move")
    assert r.group.moved == 24 and not any(p.is_file() for p in music_dir.rglob("*.mp3"))
    for name, files in preview.clusters.items():
        assert sorted(p.name for p in (r.group.run_dir / name).iterdir()) == sorted(f.name for f in files)


def test_insufficient_disk_space_blocks_copy(settings, fake_embedder, decoder, monkeypatch):
    run("analyze", settings, fake_embedder, decoder)
    monkeypatch.setattr(tasks, "check_disk_space", lambda required, target: (False, 10))
    with pytest.raises(InsufficientDiskSpaceError) as ei:
        run("group", settings, fake_embedder, decoder, k=3)
    assert "Required:" in str(ei.value) and "Available: 10 bytes" in str(ei.value)
    assert not Path(settings.output_dir).exists()


def test_group_requires_enough_cached_tracks(settings, fake_embedder, decoder):
    with pytest.raises(RuntimeError, match="cannot be split"):
        run("group", settings, fake_embedder, decoder, k=3)
    with pytest.raises(RuntimeError, match="needs at least 3"):
        run("autok", settings, fake_embedder, decoder)


def test_auto_backup_during_analysis(settings, fake_embedder, decoder):
    s = replace(settings, backup_enabled=True, backup_every_tracks=5, backup_interval_minutes=0,
                commit_batch_size=2, backup_max_keep=3)
    backups = []
    r = run("analyze", s, fake_embedder, decoder, ctx=TaskContext(backup_done=backups.append))
    assert len(backups) >= 3 and r.last_backup == backups[-1]
    kept = list_backups(s.effective_backup_folder)
    assert len(kept) == 3 and all(get_db_summary(p)[0] > 0 for p in kept)


def test_stats_and_prune_scan(settings, fake_embedder, decoder, music_dir):
    run("analyze", settings, fake_embedder, decoder)
    next(music_dir.glob("*.mp3")).unlink()
    st = run("stats", settings, fake_embedder, decoder).stats
    assert st["db_rows"] == 24 and st["files_in_folder"] == 23 and st["ready"] == 23 and st["orphans"] == 1
    assert len(run("prune_scan", settings, fake_embedder, decoder).orphan_keys) == 1


def test_empty_folder_and_unknown_kind(settings, fake_embedder, decoder, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    r = run("analyze", replace(settings, input_dir=str(empty)), fake_embedder, decoder)
    assert r.analyze is None and r.scan.files == []
    with pytest.raises(ValueError):
        run("explode", settings, fake_embedder, decoder)


# ------------------------------------------------------------------ new behaviour
import re

from audio_similarity_grouper import naming
from audio_similarity_grouper.cache_db import read_saved_key_mode


def test_log_lines_use_spaced_counter_two_decimal_percent_full_paths_and_no_eta(settings, fake_embedder, decoder):
    lines = []
    r = run("analyze", settings, fake_embedder, decoder, ctx=TaskContext(log=lambda lvl, msg: lines.append(msg)))
    ok_lines = [l for l in lines if " OK: " in l]
    assert len(ok_lines) == 24 and r.analyze.succeeded == 24
    # The current value is right-aligned to the width of the total, so the lines form columns.
    pattern = re.compile(r"^\[[ \d]{2} / 24\] \((\d{1,2}\.\d{2}%|100%)\) OK: (/|[A-Za-z]:\\).+")
    assert all(pattern.match(l) for l in ok_lines), ok_lines[:3]
    assert ok_lines[0].startswith("[ 1 / 24] (4.17%) OK: ") and ok_lines[-1].startswith("[24 / 24] (100%) OK: ")
    assert len({l.index("] (") for l in ok_lines}) == 1
    assert not any("ETA" in l for l in lines)


def test_progress_phases_are_specific(settings, fake_embedder, decoder):
    phases = []
    run("analyze", settings, fake_embedder, decoder,
        ctx=TaskContext(progress=lambda ph, d, t: phases.append(ph)))
    assert tasks.PHASE_SCAN in phases and tasks.PHASE_EXTRACT in phases and tasks.PHASE_MODEL in phases


def test_task_reports_peak_memory(settings, fake_embedder, decoder):
    r = run("analyze", settings, fake_embedder, decoder)
    assert r.peak_private_bytes > 0 and r.peak_working_set > 0


def test_hash_keys_are_cached_by_path_size_and_mtime(settings, fake_embedder, decoder, monkeypatch):
    s = replace(settings, cache_key_mode="sha256")
    calls = []
    real = naming.hash_file
    monkeypatch.setattr(tasks, "hash_file", lambda p, m, **kw: calls.append(p) or real(p, m, **kw))
    run("analyze", s, fake_embedder, decoder)
    assert len(calls) == 24 and all(len(k) == 64 for k in db_keys(s))
    run("analyze", s, fake_embedder, decoder)
    assert len(calls) == 24  # Second scan: every hash came from the cache table.


def test_rekey_converts_existing_fingerprints_without_reanalysis(settings, fake_embedder, decoder):
    run("analyze", settings, fake_embedder, decoder)
    before = sorted(db_keys(settings))
    s2 = replace(settings, cache_key_mode="filename_with_extension")
    r = execute_task(TaskContext(), TaskRequest("rekey", s2, old_key_mode="alnum_and_ascii_dash_only"))
    assert r.rekey.renamed == 24 and r.rekey.conflicts == 0 and r.rekey.unmatched_rows == 0
    after = db_keys(s2)
    assert sorted(after) != before and all(k.endswith((".mp3", ".flac")) for k in after)
    assert read_saved_key_mode(s2.effective_cache_config_path) == "filename_with_extension"
    FakeLoads = fake_embedder.loads
    r2 = run("analyze", s2, fake_embedder, decoder)
    assert r2.analyze.pending == 0 and fake_embedder.loads == FakeLoads  # Nothing re-analyzed, no model load.


def test_input_folder_lock_does_not_block_reading(settings, fake_embedder, decoder):
    from audio_similarity_grouper.platform_utils import FolderLock
    with FolderLock(settings.input_dir):
        assert run("analyze", settings, fake_embedder, decoder).analyze.succeeded == 24


def test_new_installations_identify_files_by_blake3_and_share_identical_copies(settings, fake_embedder, decoder,
                                                                             music_dir):
    import blake3
    s = replace(settings, cache_key_mode=tasks.AppSettings().cache_key_mode)
    assert s.cache_key_mode == "blake3"
    copy = music_dir / "Copies" / "Same Audio, Other Name.mp3"
    copy.parent.mkdir()
    original = sorted(music_dir.rglob("*.mp3"))[0]
    copy.write_bytes(original.read_bytes())
    r = run("analyze", s, fake_embedder, decoder)
    keys = db_keys(s)
    assert all(len(k) == 64 and int(k, 16) >= 0 for k in keys)  # Plain digests, never 'digest#size'.
    assert blake3.blake3(original.read_bytes()).hexdigest() in keys
    # The identical copy shares the original's fingerprint: analyzed once, no collision, both grouped.
    assert r.analyze.succeeded == 24 and len(keys) == 24 and len(r.scan.resolution.entries) == 25
    assert not r.scan.resolution.collision_groups and not r.scan.resolution.skipped
    g = run("group", s, fake_embedder, decoder, k=3, output_mode="preview")
    assert g.group.assignment.total_files == 25
    # Scanned paths may be Windows long paths ('\\\\?\\C:\\...'): compare their standard form.
    by_file = {Path(display_path(fp)): name for name, fp in g.group.assignment.iter_items()}
    assert by_file[copy] == by_file[original]
    # Adding or removing a copy never changes the original's key (no re-analysis).
    copy.unlink()
    assert run("analyze", s, fake_embedder, decoder).analyze.pending == 0


def test_grouping_uses_only_the_current_input_folder_even_with_a_shared_database(settings, fake_embedder,
                                                                                 decoder, tmp_path):
    other = tmp_path / "Other Library"
    for i in range(9):
        write_track(other, f"Other {i:02d}.mp3", genre=i % 3, size_pad=1000 + i)
    run("analyze", settings, fake_embedder, decoder)
    s_other = replace(settings, input_dir=str(other))
    run("analyze", s_other, fake_embedder, decoder)
    assert get_db_summary(settings.effective_cache_db_path)[0] == 33  # Both folders in one database.
    g = run("group", replace(s_other, output_dir=str(tmp_path / "OtherOut")), fake_embedder, decoder,
            k=3, output_mode="preview")
    assert g.group.assignment.total_files == 9  # Only the files of the selected input folder.
    assert all(Path(display_path(fp)).parent == other for _, fp in g.group.assignment.iter_items())
    a = run("autok", s_other, fake_embedder, decoder)
    assert max(r.k for r in a.autok.results) <= 8  # Bounded by the 9 files of this folder, not 33.


def test_stopping_saves_everything_analyzed_and_says_so(settings, fake_embedder, decoder):
    control = TaskControl()
    seen = []

    def log(level, msg):
        seen.append(msg)
        if sum(" OK: " in m for m in seen) == 5:
            control.stop()

    s = replace(settings, commit_batch_size=100, decode_workers=1)
    r = run("analyze", s, fake_embedder, decoder, ctx=TaskContext(control=control, log=log))
    saved = get_db_summary(s.effective_cache_db_path)[0]
    assert r.cancelled and 5 <= saved < 24 and saved == r.analyze.succeeded
    assert any(m.startswith(f"[DATABASE] Progress saved: {saved} new fingerprint(s)") for m in seen)


def test_log_messages_are_single_line(settings, fake_embedder, decoder, music_dir):
    write_track(music_dir, "Broken.mp3", marker=b"CORRUPT")
    lines = []
    run("analyze", settings, fake_embedder, decoder, ctx=TaskContext(log=lambda lvl, msg: lines.append(msg)))
    run("group", settings, fake_embedder, decoder, ctx=TaskContext(log=lambda lvl, msg: lines.append(msg)),
        k=3, output_mode="copy")
    assert lines and not [l for l in lines if "\n" in l]
    assert any(l.startswith("[DONE] Output folder: ") and " | Copied: 24 | " in l for l in lines)
    assert any("SKIPPED: " in l and " | Reason: " in l for l in lines)
