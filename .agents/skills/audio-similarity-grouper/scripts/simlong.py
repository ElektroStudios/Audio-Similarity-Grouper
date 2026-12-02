"""
pytest plugin that simulates Windows extended-length paths ('\\\\?\\C:\\...') on Linux and macOS.

On Windows, 'paths.io_path' turns every root folder into an extended path, and every place that shows a path to
the user (or writes it to an M3U8 playlist) must convert it back with 'display_path'/'display_text'. Those
conversions are no-ops on other systems, so a missing conversion is invisible there. This plugin makes them
visible: 'io_path' prepends a unique temporary '__LONG__' prefix (a symbolic link to '/', so the files stay reachable)
and the display functions remove it. Any test that leaks that prefix into a visible text, a playlist or a
path comparison fails, exactly like it would with '\\\\?\\' on Windows.

Usage (from the project root, Linux or macOS):
    SKILL_DIR=.agents/skills/audio-similarity-grouper
    PYTHONPATH="$SKILL_DIR/scripts:src${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -p simlong --ignore=tests/test_paths.py
(tests/test_paths.py checks the real conversion functions, which this plugin replaces.)
"""
import os
import tempfile
from pathlib import Path

PREFIX = ""
_temp_dir = None
_patches = []


def io_path(p):
    text = str(p)
    if not PREFIX or text == PREFIX or text.startswith(PREFIX + "/") or not os.path.isabs(text):
        return Path(text)
    return Path(PREFIX + os.path.abspath(text))


def to_standard_path(text):
    text = str(text)
    if PREFIX and text == PREFIX:
        return "/"
    return text[len(PREFIX):] if PREFIX and text.startswith(PREFIX + "/") else text


def display_path(p):
    return to_standard_path(p)


def display_text(t):
    return t.replace(PREFIX + "/", "/") if PREFIX else t


def pytest_configure(config):
    global PREFIX, _temp_dir
    if os.name == "nt":
        raise RuntimeError("simlong is for Linux and macOS; Windows already uses real extended paths.")
    if _temp_dir is not None:
        raise RuntimeError("simlong is already configured in this process.")
    _temp_dir = tempfile.TemporaryDirectory(prefix="asg-simlong-")
    PREFIX = str(Path(_temp_dir.name).resolve() / "__LONG__")
    try:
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
                    _patches.append((module, name, getattr(module, name)))
                    setattr(module, name, fn)
    except BaseException:
        pytest_unconfigure(config)
        raise


def pytest_unconfigure(config):
    global PREFIX, _temp_dir
    while _patches:
        module, name, original = _patches.pop()
        setattr(module, name, original)
    if _temp_dir is not None:
        _temp_dir.cleanup()
        _temp_dir = None
    PREFIX = ""
