import json
from pathlib import Path

import pytest

from audio_similarity_grouper.scanner import ScanCancelled, scan_audio_files
from audio_similarity_grouper.settings import (DEFAULT_ENABLED_EXTENSIONS, STANDARD_EXTENSIONS, AppSettings,
                                               load_settings, normalize_extension, parse_excluded_folders,
                                               save_settings)


# ------------------------------------------------------------------ settings
def test_settings_roundtrip(tmp_path):
    s = AppSettings(theme="Dark", custom_extensions=[".ape"], normalization="l2", autok_engine="full",
                    backup_interval_minutes=15, backup_every_tracks=250, fixed_k=42, cluster_mode="auto",
                    auto_unattended=True, output_mode="m3u8")
    path = save_settings(s, tmp_path / "s.json")
    loaded = load_settings(path)
    assert loaded == s


def test_from_dict_coerces_ignores_unknown_and_clamps_enums():
    s = AppSettings.from_dict({"fixed_k": "12", "theme": "Neon", "output_mode": "burn", "unknown": 1,
                               "enabled_extensions": "not-a-list", "prevent_sleep": 0, "normalization": "l2",
                               "cache_key_mode": "sha128", "inference_engine": "gpu"})
    assert s.fixed_k == 12 and s.theme == "System" and s.output_mode == "copy"
    assert s.enabled_extensions == list(DEFAULT_ENABLED_EXTENSIONS)
    assert s.prevent_sleep is False and s.normalization == "l2"
    assert s.cache_key_mode == "blake3" and s.inference_engine == "auto"  # Invalid -> the default.


def test_new_defaults():
    s = AppSettings()
    assert s.fixed_k == 10
    assert s.decode_workers == 2 and s.db_collision_policy == "disambiguate_size"
    assert s.show_tray_icon and s.show_log and s.sample_duration_sec == 180
    assert ".alac" not in STANDARD_EXTENSIONS and ".m4b" not in s.enabled_extensions
    assert {".wv", ".ape", ".mpc", ".tta", ".opus", ".aiff"} <= set(s.enabled_extensions)
    assert s.autok_candidates_preview() == list(range(10, 21))
    assert AppSettings(autok_min=10, autok_max=20, autok_step=4).autok_candidates_preview() == [10, 14, 18, 20]
    assert s.cache_key_mode == "blake3" and s.backup_interval_minutes == 60 and s.backup_max_keep == 2


def test_settings_keep_what_the_user_typed_but_tasks_get_absolute_paths(tmp_path):
    s = AppSettings(input_dir="Music", output_dir="..\\Out" if __import__("os").name == "nt" else "../Out",
                    cache_db_path="data/cache.db", backup_folder="", ffmpeg_path="ffmpeg")
    r = s.resolved(tmp_path / "App")
    assert s.input_dir == "Music"  # The settings file keeps the relative path.
    assert r.input_dir == str(tmp_path / "App" / "Music") and r.output_dir == str(tmp_path / "Out")
    assert r.cache_db_path == str(tmp_path / "App" / "data" / "cache.db") and r.backup_folder == ""
    assert r.ffmpeg_path == "ffmpeg"  # A bare command name is still searched on the PATH.
    assert AppSettings(ffmpeg_path="tools/ffmpeg.exe").resolved(tmp_path).ffmpeg_path == \
        str(tmp_path / "tools" / "ffmpeg.exe")


def test_old_alac_extension_is_dropped(tmp_path):
    p = tmp_path / "audio_similarity_grouper.settings.json"
    p.write_text(json.dumps({"fixed_k": 7, "enabled_extensions": [".mp3", ".alac"], "theme": "Dark"}),
                 encoding="utf-8")
    s = load_settings(p)
    assert s.fixed_k == 7 and s.theme == "Dark" and s.enabled_extensions == [".mp3"]


def test_corrupted_settings_file_returns_defaults(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{not json", encoding="utf-8")
    assert load_settings(p) == AppSettings()
    p.write_text(json.dumps([1, 2]), encoding="utf-8")
    assert load_settings(p) == AppSettings()


@pytest.mark.parametrize("raw, expected", [("ape", ".ape"), (".WV", ".wv"), ("  .Mp4 ", ".mp4")])
def test_normalize_extension(raw, expected):
    assert normalize_extension(raw) == expected


@pytest.mark.parametrize("raw", ["", ".", "a b", ".m p3", "..mp3", "*.mp3"])
def test_normalize_extension_rejects_invalid(raw):
    with pytest.raises(ValueError):
        normalize_extension(raw)


def test_validate_reports_problems():
    s = AppSettings(enabled_extensions=[], custom_extensions=[], fixed_k=1, autok_min=10, autok_max=5,
                    cluster_prefix="bad/name", sample_duration_sec=-1)
    errors = "\n".join(s.validate()).lower()
    for fragment in ("extension", "fixed number", "maximum", "prefix", "sample duration"):
        assert fragment in errors
    assert AppSettings().validate() == []


def test_active_extensions_union_and_recent_list():
    s = AppSettings(enabled_extensions=[".mp3"], custom_extensions=[".APE"])
    assert s.active_extensions == {".mp3", ".ape"}
    for i in range(12):
        s.add_recent_input_dir(f"/music/{i}")
    s.add_recent_input_dir("/music/5")
    assert len(s.recent_input_dirs) == 10 and Path(s.recent_input_dirs[0]) == Path("/music/5")


def test_parse_excluded_folders():
    assert parse_excluded_folders(" Podcasts, samples ,,SAMPLES, _Inc ") == ["Podcasts", "samples", "_Inc"]


# ------------------------------------------------------------------ scanner
@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "lib"
    for rel in ("a.mp3", "B.FLAC", "c.ape", "notes.txt", "Sub/d.MP3", "Sub/Deep/e.wav", "Podcasts/p.mp3",
                "Sub/SAMPLES/s.mp3", "Other/samples-not/x.mp3"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    return root


def names(result):
    return sorted(p.name for p in result.files)


def test_scan_filters_extensions_case_insensitive(tree):
    res = scan_audio_files(tree, {".mp3", ".flac", ".wav"}, recursive=True)
    assert names(res) == ["B.FLAC", "a.mp3", "d.MP3", "e.wav", "p.mp3", "s.mp3", "x.mp3"]
    assert res.stats.audio_found == 7 and res.stats.entries_inspected == 9


def test_scan_custom_extension(tree):
    res = scan_audio_files(tree, {".ape"}, recursive=True)
    assert names(res) == ["c.ape"]


def test_scan_top_level_only(tree):
    assert names(scan_audio_files(tree, {".mp3", ".flac"}, recursive=False)) == ["B.FLAC", "a.mp3"]


def test_scan_excludes_folder_names_at_any_depth(tree):
    res = scan_audio_files(tree, {".mp3"}, recursive=True, excluded_folder_names=["podcasts", "Samples"])
    assert names(res) == ["a.mp3", "d.MP3", "x.mp3"]
    assert res.stats.excluded_folders_skipped == 2


def test_scan_progress_and_cancel(tree):
    seen = []
    scan_audio_files(tree, {".mp3"}, progress=lambda st, label: seen.append(st.audio_found), progress_interval_sec=0)
    assert seen and seen[-1] == 5
    with pytest.raises(ScanCancelled):
        scan_audio_files(tree, {".mp3"}, should_stop=lambda: True)


def test_scan_validates_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_audio_files(tmp_path / "missing", {".mp3"})
    with pytest.raises(ValueError):
        scan_audio_files(tmp_path, set())


def test_cluster_prefix_rejects_characters_not_allowed_in_folder_names():
    from audio_similarity_grouper.settings import strip_invalid_folder_name_chars
    for bad in ("Cluster*", "A:B", 'Q"', "a/b", "a\\b", "x|y", "why?", "<x>", "tab\there"):
        assert any("prefix" in e for e in AppSettings(cluster_prefix=bad).validate()), bad
    assert not any("prefix" in e for e in AppSettings(cluster_prefix="Grupo_ñ #1 (Rock) - ").validate())
    assert strip_invalid_folder_name_chars('Cl*u:s"t<e>r/\\|?_\x01') == "Cluster_"
