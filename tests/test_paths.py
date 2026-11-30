"""Relative paths typed by the user and Windows long (extended-length) paths."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from audio_similarity_grouper.paths import (display_path, display_text, io_path, is_path_fully_qualified,
                                            resolve_user_path, to_extended_path, to_standard_path)
from audio_similarity_grouper.settings import app_base_dir
from audio_similarity_grouper.tasks import TaskContext, TaskRequest, execute_task
from conftest import write_track


@pytest.mark.parametrize("typed, extended, standard", [
    (r"C:\Music\a.mp3", "\\\\?\\C:\\Music\\a.mp3", r"C:\Music\a.mp3"),
    (r"C:/Music//Rock/../a.mp3", "\\\\?\\C:\\Music\\a.mp3", r"C:\Music\a.mp3"),  # Normalized first.
    (r"\\Server\Share\Music", "\\\\?\\UNC\\Server\\Share\\Music", r"\\Server\Share\Music"),
    ("//Server/Share", "\\\\?\\UNC\\Server\\Share", r"\\Server\Share"),
])
def test_extended_paths_roundtrip(typed, extended, standard):
    assert to_extended_path(typed) == extended
    assert to_standard_path(extended) == standard


@pytest.mark.parametrize("value", [
    "", "   ", "relative\\file.mp3", "C:file.mp3", "\\Folder\\file.mp3", "\\\\Server", "\\\\\\Share",
    "\\\\?\\C:\\already", "\\\\.\\COM1", "\\\\?\\Volume{0b1c}\\x",
])
def test_paths_that_must_stay_unchanged(value):
    assert to_extended_path(value) == value


def test_standard_form_only_for_paths_with_a_standard_equivalent():
    assert to_standard_path("\\\\?\\UNC\\srv\\share\\x.mp3") == "\\\\srv\\share\\x.mp3"
    assert to_standard_path("\\\\?\\Volume{0b1c}\\x") == "\\\\?\\Volume{0b1c}\\x"
    assert to_standard_path("\\\\?\\C:") == "\\\\?\\C:"  # 'C:' alone would be drive-relative.
    assert to_standard_path("\\\\?\\UNC\\srv") == "\\\\?\\UNC\\srv"  # No share: no standard equivalent.
    assert to_standard_path(r"C:\plain") == r"C:\plain"


def test_fully_qualified_rules():
    assert is_path_fully_qualified(r"C:\x") and is_path_fully_qualified("c:/x")
    assert is_path_fully_qualified(r"\\srv\share") and is_path_fully_qualified("//srv/share/x")
    assert not is_path_fully_qualified("C:x") and not is_path_fully_qualified(r"\x")
    assert not is_path_fully_qualified(r"\\srv") and not is_path_fully_qualified(r"\\srv\\")


def test_messages_always_show_standard_paths():
    text = "OK: \\\\?\\C:\\Music\\a.mp3 | \\\\?\\UNC\\srv\\share\\b.mp3 | \\\\?\\Volume{x}\\c"
    assert display_text(text) == "OK: C:\\Music\\a.mp3 | \\\\srv\\share\\b.mp3 | \\\\?\\Volume{x}\\c"
    seen = []
    ctx = TaskContext(log=lambda level, msg: seen.append(msg))
    ctx.log("info", "Copying \\\\?\\D:\\Out\\x.mp3")
    assert seen == ["Copying D:\\Out\\x.mp3"]


def test_relative_paths_and_variables_are_resolved_against_the_application_folder(tmp_path, monkeypatch):
    base = tmp_path / "App" / "bin"
    base.mkdir(parents=True)
    assert resolve_user_path(os.path.join(".", "..", "cache.db"), base) == str(tmp_path / "App" / "cache.db")
    assert resolve_user_path("Music", base) == str(base / "Music")
    monkeypatch.setenv("ASG_TEST_ROOT", str(tmp_path))
    var = "%ASG_TEST_ROOT%" if os.name == "nt" else "$ASG_TEST_ROOT"
    assert resolve_user_path(os.path.join(var, "x"), base) == str(tmp_path / "x")
    assert resolve_user_path("  ", base) == ""
    assert resolve_user_path(f'"{tmp_path}"', base) == str(tmp_path)  # Quotes pasted from Explorer.


def test_tasks_accept_relative_input_output_and_database_paths(settings, fake_embedder, decoder, music_dir,
                                                               tmp_path):
    base = app_base_dir()
    try:
        rel = lambda p: os.path.relpath(p, base)  # noqa: E731
        relative = replace(settings, input_dir=rel(music_dir), output_dir=rel(tmp_path / "RelOut"),
                           cache_db_path=rel(tmp_path / "rel-db" / "cache.db"))
    except ValueError:
        pytest.skip("The temporary folder is on another drive than the application.")
    assert not os.path.isabs(relative.input_dir)
    lines = []
    r = execute_task(TaskContext(log=lambda lvl, msg: lines.append(msg)), TaskRequest("analyze", relative),
                     fake_embedder, decoder)
    assert r.analyze.succeeded == 24 and (tmp_path / "rel-db" / "cache.db").is_file()
    assert any(f"in: {music_dir}" in line for line in lines)  # The log shows the resolved, absolute path.
    g = execute_task(TaskContext(), TaskRequest("group", relative, k=3, output_mode="copy"), fake_embedder, decoder)
    assert g.group.run_dir == tmp_path / "RelOut" / "Clusters_K03"
    assert relative.resolved().input_dir == str(music_dir)


def _long_folder(root: Path) -> Path:
    """A folder whose path is longer than Windows' 260-character MAX_PATH."""
    deep = root
    while len(str(deep)) < 300:
        deep = deep / ("Very Long Folder Name For Testing " + "x" * 20)
    return deep


def test_long_paths_end_to_end(settings, fake_embedder, decoder, tmp_path):
    """Scan, hash, analyze, copy and write playlists below folders longer than 260 characters."""
    music = _long_folder(tmp_path / "LongMusic")
    os.makedirs(io_path(music))
    for i in range(6):
        target = Path(str(io_path(music)))
        write_track(target, f"Artist {i % 3} - Long Path Track {i:02d}.mp3", genre=i % 3, size_pad=i)
    out = _long_folder(tmp_path / "LongOut")
    s = replace(settings, input_dir=str(music), output_dir=str(out), fixed_k=2, cache_key_mode="sha256")
    lines = []
    ctx = TaskContext(log=lambda lvl, msg: lines.append(msg))
    r = execute_task(ctx, TaskRequest("analyze", s), fake_embedder, decoder)
    assert r.analyze.succeeded == 6 and len(str(r.scan.files[0])) > 300
    g = execute_task(ctx, TaskRequest("group", s, k=2, output_mode="copy"), fake_embedder, decoder)
    copied = [p for p in Path(str(io_path(g.group.run_dir))).rglob("*.mp3")]
    assert g.group.copied == 6 and len(copied) == 6
    m = execute_task(ctx, TaskRequest("group", s, k=2, output_mode="m3u8"), fake_embedder, decoder)
    playlist = next(Path(str(io_path(m.group.run_dir))).glob("*.m3u8")).read_text(encoding="utf-8")
    assert "\\\\?\\" not in playlist and str(music) in playlist  # Players get standard paths.
    assert not any("\\\\?\\" in line for line in lines)  # The log only shows standard paths.
    assert display_path(r.scan.files[0]).startswith(str(music))
