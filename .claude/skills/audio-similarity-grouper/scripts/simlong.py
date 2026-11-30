"""
pytest plugin that simulates Windows extended-length paths ('\\\\?\\C:\\...') on Linux and macOS.

On Windows, 'paths.io_path' turns every root folder into an extended path, and every place that shows a path to
the user (or writes it to an M3U8 playlist) must convert it back with 'display_path'/'display_text'. Those
conversions are no-ops on other systems, so a missing conversion is invisible there. This plugin makes them
visible: 'io_path' prepends the prefix '/tmp/__LONG__' (a symbolic link to '/', so the files stay reachable)
and the display functions remove it. Any test that leaks '/tmp/__LONG__' into a visible text, a playlist or a
path comparison fails, exactly like it would with '\\\\?\\' on Windows.

Usage (from the project root, Linux or macOS):
    PYTHONPATH=.claude/skills/audio-similarity-grouper/scripts \
        python -m pytest -p simlong --deselect tests/test_paths.py
(tests/test_paths.py checks the real conversion functions, which this plugin replaces.)
"""
import os
from pathlib import Path

PREFIX = "/tmp/__LONG__"


def io_path(p):
    text = str(p)
    if text.startswith(PREFIX) or not os.path.isabs(text):
        return Path(text)
    return Path(PREFIX + os.path.abspath(text))


def to_standard_path(text):
    text = str(text)
    return text[len(PREFIX):] if text.startswith(PREFIX + "/") else text


def display_path(p):
    return to_standard_path(p)


def display_text(t):
    return t.replace(PREFIX + "/", "/")


def pytest_configure(config):
    if os.name == "nt":
        raise RuntimeError("simlong is for Linux and macOS; Windows already uses real extended paths.")
    if not os.path.islink(PREFIX):
        os.symlink("/", PREFIX)
    import audio_similarity_grouper.gui.main_window as main_window
    import audio_similarity_grouper.naming as naming
    import audio_similarity_grouper.output as output
    import audio_similarity_grouper.paths as paths
    import audio_similarity_grouper.tasks as tasks
    for module in (paths, tasks, output, naming, main_window):
        for name, fn in (("io_path", io_path), ("display_path", display_path), ("display_text", display_text),
                         ("to_standard_path", to_standard_path)):
            if hasattr(module, name):
                setattr(module, name, fn)
