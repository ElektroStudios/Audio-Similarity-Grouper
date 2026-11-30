import ctypes

import pytest

from audio_similarity_grouper import formatting
from audio_similarity_grouper.formatting import (SFBS_FLAGS_ROUND_TO_NEAREST_DISPLAYED_DIGIT, format_byte_size,
                                                 format_byte_size_fallback, format_counter, format_eta, format_float,
                                                 format_int, format_percent)


@pytest.mark.parametrize("value, expected", [
    (0, "0"), (999, "999"), (1000, "1,000"), (1024, "1,024"), (5000, "5,000"), (12986, "12,986"),
    (1_234_567, "1,234,567"), (12986.9, "12,986"),
])
def test_format_int_thousands_separators(value, expected):
    assert format_int(value) == expected


def test_format_float():
    assert format_float(52428.8, 1) == "52,428.8"


@pytest.mark.parametrize("done, total, expected", [
    (0, 12941, "0%"), (12941, 12941, "100%"), (13000, 12941, "100%"), (10648, 12941, "82.28%"),
    (1240, 12986, "9.55%"), (12940, 12941, "99.99%"), (1, 1_000_000, "0.00%"), (1, 0, "0%"), (5, 10, "50.00%"),
])
def test_format_percent_two_decimals_no_padding(done, total, expected):
    result = format_percent(done, total)
    assert result == expected and not result.startswith(" ")


def test_format_counter_uses_spaced_slash():
    assert format_counter(10648, 12941) == "[10,648 / 12,941]"


@pytest.mark.parametrize("num, expected", [
    (0, "0 bytes"), (1, "1 bytes"), (1023, "1,023 bytes"), (1024, "1.00 KB"), (1536, "1.50 KB"),
    (12_345, "12.1 KB"), (123_456, "121 KB"), (52_428_800, "50.0 MB"), (54_945_382, "52.4 MB"),
    (5 * 1024 ** 3, "5.00 GB"), (1024 ** 4, "1.00 TB"),
])
def test_fallback_byte_size(num, expected):
    assert format_byte_size_fallback(num) == expected


def test_format_byte_size_negative_raises():
    with pytest.raises(ValueError):
        format_byte_size(-1)


def test_format_byte_size_uses_fallback_without_native_api(monkeypatch):
    monkeypatch.setattr(formatting, "_get_strformatbytesizeex", lambda: None)
    assert format_byte_size(54_945_382) == "52.4 MB"


def test_format_byte_size_prefers_native_strformatbytesizeex(monkeypatch):
    calls = []

    def fake_native(num, flags, buf, size):
        calls.append((num, flags, size))
        ctypes.memmove(buf, ctypes.create_unicode_buffer("52.4 MB"), len("52.4 MB") * ctypes.sizeof(ctypes.c_wchar))
        return 0  # S_OK

    monkeypatch.setattr(formatting, "_get_strformatbytesizeex", lambda: fake_native)
    assert format_byte_size(54_945_382) == "52.4 MB"
    assert calls == [(54_945_382, SFBS_FLAGS_ROUND_TO_NEAREST_DISPLAYED_DIGIT, 64)]


def test_format_byte_size_native_failure_falls_back(monkeypatch):
    monkeypatch.setattr(formatting, "_get_strformatbytesizeex", lambda: (lambda *a: -2147024809))  # E_INVALIDARG
    assert format_byte_size(2048) == "2.00 KB"


@pytest.mark.parametrize("sec, expected", [
    (0, "00:00:00"), (59.9, "00:00:59"), (3661, "01:01:01"), (-1, "--:--:--"), (float("inf"), "--:--:--"),
])
def test_format_eta(sec, expected):
    assert format_eta(sec) == expected


def test_aligned_counter_keeps_log_columns():
    from audio_similarity_grouper.formatting import format_counter
    assert format_counter(1, 12974, aligned=True) == "[     1 / 12,974]"
    assert format_counter(10648, 12974, aligned=True) == "[10,648 / 12,974]"
    assert format_counter(7, 18, aligned=True) == "[ 7 / 18]" and format_counter(7, 18) == "[7 / 18]"
    widths = {len(format_counter(i, 12974, aligned=True)) for i in (1, 9, 10, 999, 1000, 12974)}
    assert widths == {len("[12,974 / 12,974]")}


def test_sentence_lines_only_break_after_sentences_of_long_paragraphs():
    from audio_similarity_grouper.formatting import sentence_lines
    long_text = ("Changing any setting in this section changes the acoustic fingerprints and requires resetting the "
                 "database. You will always be asked before anything is deleted.")
    assert sentence_lines(long_text) == long_text.replace("database. You", "database.\nYou")
    assert sentence_lines("Short. Text.") == "Short. Text."  # Short paragraphs stay on one line.
    abbreviations = ("Name prefix of each folder (e.g. 'Cluster_' creates 'Cluster_01', 'Cluster_02'), version "
                     "1.0.5 included, etc. and more words to make it long.")
    assert "\n" not in sentence_lines(abbreviations)
    kept = "First line:\n" + long_text
    assert sentence_lines(kept).startswith("First line:\nChanging")
    assert sentence_lines("<b>rich text. Is never touched by this function at all, whatever its length is.</b>") \
        .count("\n") == 0
    for line in sentence_lines(long_text * 3).split("\n"):
        assert line.endswith(".") and not line.startswith(" ")


def test_single_line_for_log_entries():
    from audio_similarity_grouper.formatting import single_line
    assert single_line("[BACKUP] Automatic backup created:\n    C:\\db.db") == "[BACKUP] Automatic backup created: C:\\db.db"
    assert single_line("one\r\ntwo\n\n three") == "one two three"
    assert single_line("unchanged") == "unchanged"
