import unicodedata
from pathlib import Path

import pytest

from audio_similarity_grouper.naming import get_cache_key, normalize_track_name, resolve_audio_cache_keys


def test_docstring_example():
    assert normalize_track_name('Ar tis ta & Co. – "Título" (Live) [2025] #1!') == "artistaco-títulolive20251"


@pytest.mark.parametrize("dash", ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212",
                                  "\uFE58", "\uFE63", "\uFF0D", "-"])
def test_unicode_dashes_become_ascii_hyphen(dash):
    assert normalize_track_name(f"AC{dash}DC") == "ac-dc"


def test_nfc_and_nfd_accents_produce_the_same_key():
    nfc = unicodedata.normalize("NFC", "Canción Número Única")
    nfd = unicodedata.normalize("NFD", "Canción Número Única")
    assert nfc != nfd
    assert normalize_track_name(nfc) == normalize_track_name(nfd) == "canciónnúmeroúnica"


def test_ordinal_indicators_are_stripped():
    assert normalize_track_name("1º Concierto 2ª Parte") == "1concierto2parte"


def test_other_letters_and_digits_kept():
    assert normalize_track_name("Ñandú ß Straße 東京 ٣") == "ñandúßstraße東京٣"


def test_empty_after_cleaning_falls_back_to_stripped_text():
    assert normalize_track_name("  !!! ") == "!!!"


def test_cache_key_has_no_extension_and_ignores_case():
    assert get_cache_key(Path("/x/My Song (Live).MP3")) == get_cache_key(Path("/y/my song live.flac")) == "mysonglive"


def _files(tmp_path, *specs):
    out = []
    for rel, size in specs:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * size)
        out.append(p)
    return out


def test_skip_policy_keeps_first_and_skips_colliding(tmp_path):
    a, b, c = _files(tmp_path, ("A/Song – One.mp3", 10), ("B/song - one.flac", 20), ("Other.mp3", 5))
    res = resolve_audio_cache_keys([a, b, c], "skip")
    assert res.entries == [(a, "song-one"), (c, "other")]
    assert res.skipped == [b]
    assert res.collision_groups == {"song-one": [a, b]}
    assert res.colliding_file_count == 2


def test_disambiguate_policy_only_touches_colliding_files(tmp_path):
    a, b, c = _files(tmp_path, ("A/Song.mp3", 10), ("B/song.flac", 20), ("Unique.mp3", 5))
    res = resolve_audio_cache_keys([a, b, c], "disambiguate_size")
    assert dict((p, k) for p, k in res.entries) == {a: "song#10", b: "song#20", c: "unique"}
    assert res.skipped == []


def test_disambiguate_same_size_duplicate_is_skipped(tmp_path):
    a, b = _files(tmp_path, ("A/Song.mp3", 10), ("B/SONG.mp3", 10))
    res = resolve_audio_cache_keys([a, b], "disambiguate_size")
    assert res.entries == [(a, "song#10")]
    assert res.skipped == [b]


def test_invalid_policy_raises(tmp_path):
    with pytest.raises(ValueError):
        resolve_audio_cache_keys([], "rename")


def test_key_resolution_never_renames_audio_files(tmp_path):
    files = _files(tmp_path, ("A/Song.mp3", 10), ("B/song.mp3", 20), ("C/SONG!.mp3", 20))
    before = sorted(p.name for p in tmp_path.rglob("*") if p.is_file())
    resolve_audio_cache_keys(files, "skip")
    resolve_audio_cache_keys(files, "disambiguate_size")
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == before


# ------------------------------------------------------------------ key modes
import hashlib
import zlib

from audio_similarity_grouper.naming import (HASH_KEY_MODES, KEY_MODE_FILENAME, KEY_MODE_FILENAME_EXT,
                                             KEY_MODE_FULL_PATH, KEY_MODES, hash_file, make_key_function, path_key)


def test_key_mode_filename_normalizes_the_name_without_extension(tmp_path):
    f = tmp_path / "AC–DC - Thunder (Live).MP3"
    assert make_key_function(KEY_MODE_FILENAME)(f) == "ac-dc-thunderlive"
    assert KEY_MODE_FILENAME == "alnum_and_ascii_dash_only"  # Stored in settings and database config files.


def test_key_mode_filename_with_extension(tmp_path):
    key_of = make_key_function(KEY_MODE_FILENAME_EXT)
    assert key_of(tmp_path / "My Song.MP3") == "mysong.mp3"
    assert key_of(tmp_path / "My Song.flac") != key_of(tmp_path / "My Song.mp3")


def test_key_mode_full_path_is_case_and_unicode_insensitive(tmp_path):
    import unicodedata
    a = tmp_path / unicodedata.normalize("NFD", "Canción") / "SONG.mp3"
    b = tmp_path / unicodedata.normalize("NFC", "canción") / "song.MP3"
    assert path_key(a) == path_key(b) and "/" in path_key(a)
    assert make_key_function(KEY_MODE_FULL_PATH) is path_key


def test_key_mode_full_path_never_collides_on_equal_names(tmp_path):
    files = _files(tmp_path, ("Rock/Intro.mp3", 10), ("Jazz/Intro.mp3", 10), ("Pop/intro.MP3", 10))
    by_name = resolve_audio_cache_keys(files, "skip")
    by_path = resolve_audio_cache_keys(files, "skip", key_function=make_key_function(KEY_MODE_FULL_PATH))
    assert len(by_name.entries) == 1 and len(by_name.skipped) == 2 and by_name.colliding_file_count == 3
    assert len(by_path.entries) == 3 and len({k for _, k in by_path.entries}) == 3
    assert by_path.collision_groups == {} and by_path.skipped == []


@pytest.mark.parametrize("mode", HASH_KEY_MODES)
def test_hash_key_modes_match_reference_implementations(tmp_path, mode):
    f = tmp_path / "x.bin"
    data = bytes(range(256)) * 10_000
    f.write_bytes(data)
    if mode == "crc32":
        expected = f"{zlib.crc32(data) & 0xFFFFFFFF:08x}"
    elif mode == "blake3":
        import blake3
        expected = blake3.blake3(data).hexdigest()
    elif mode == "xxh3_128":
        import xxhash
        expected = xxhash.xxh3_128_hexdigest(data)
    else:
        expected = hashlib.new(mode, data).hexdigest()
    assert hash_file(f, mode, chunk_size=4096) == expected == make_key_function(mode)(f)


@pytest.mark.parametrize("mode, expected", [
    # Published check values for the 9 ASCII bytes "123456789" (CRC catalogue, RFC 1321, FIPS 180).
    ("crc32", "cbf43926"),
    ("md5", "25f9e794323b453885f5181f1b624d0b"),
    ("sha1", "f7c3bc1d808e04732adf679965ccc34ca7ae3441"),
    ("sha256", "15e2b0d3c33891ebb0f1ef609ec419420c20e320ce94c65fbc8c3312448eb225"),
])
def test_hashes_are_the_standard_ones(tmp_path, mode, expected):
    """The same values as any checksum tool (CRC-32 = IEEE 802.3, like Windows' RtlComputeCrc32 or 7-Zip)."""
    f = tmp_path / "check.bin"
    f.write_bytes(b"123456789")
    assert hash_file(f, mode) == expected


def test_crc32_matches_rtlcomputecrc32_semantics_across_chunks(tmp_path):
    """Chained updates (crc = f(crc, chunk)) must equal one pass, whatever the chunk size."""
    data = bytes((i * 7919) % 251 for i in range(3_000_001))
    f = tmp_path / "big.bin"
    f.write_bytes(data)
    expected = f"{zlib.crc32(data) & 0xFFFFFFFF:08x}"
    for chunk in (7, 4096, 1 << 20, 10 << 20):
        assert hash_file(f, "crc32", chunk_size=chunk) == expected


def test_identical_content_collides_and_is_skipped_once(tmp_path):
    a, b, c = _files(tmp_path, ("A/one.mp3", 50), ("B/two.mp3", 50), ("C/three.mp3", 60))
    res = resolve_audio_cache_keys([a, b, c], "disambiguate_size", key_function=make_key_function("md5"))
    assert len(res.entries) == 2 and res.skipped == [b]  # Same bytes -> same hash and same size.


def test_unknown_key_mode_and_hash_algorithm():
    with pytest.raises(ValueError):
        make_key_function("sha128")
    with pytest.raises(ValueError):
        hash_file(Path(__file__), "sha128")
    assert len(KEY_MODES) == 11 and KEY_MODES[3:] == HASH_KEY_MODES
