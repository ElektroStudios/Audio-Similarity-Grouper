# Testing

pytest + pytest-qt, configured in `pytest.ini` (`testpaths = tests`, `pythonpath = src`, `-p no:anyio`,
warning filters for audioread). `tests/conftest.py` forces `QT_QPA_PLATFORM=offscreen` on Linux/macOS without a
display. On Windows the suite runs with real windows (that is how the maintainer runs it through `build.py`).

## Commands

From the project root, using the project's selected Python interpreter (substitute `python3` or the virtual environment interpreter if needed). Detect whether the required tools and dependencies are installed. Capture the full output and exit status; distinguish failures, skips and unavailable checks.

```bash
python -m pyflakes src tests build.py tools                      # No unused imports, no undefined names.
python -m pytest -q                                              # Full suite (about 2 minutes).
QT_SCALE_FACTOR=1.25 python -m pytest -q tests/test_gui.py       # High-DPI layouts (Windows 125 %).
QT_SCALE_FACTOR=1.5  python -m pytest -q tests/test_gui.py       # High-DPI layouts (Windows 150 %).
SKILL_DIR=.agents/skills/audio-similarity-grouper                # Adjust if the skill is installed elsewhere.
PYTHONPATH="$SKILL_DIR/scripts:src${PYTHONPATH:+:$PYTHONPATH}" \
    python -m pytest -q -p simlong --ignore=tests/test_paths.py  # Simulated Windows long paths (Linux/macOS).
```

On Windows (cmd), use `python -m pytest -q` and `set "QT_SCALE_FACTOR=1.25" && python -m pytest -q tests\test_gui.py`, then repeat at 1.5; clear the variable afterwards with `set "QT_SCALE_FACTOR="`. In PowerShell, use `$env:QT_SCALE_FACTOR = '1.25'` or `'1.5'`, then run `python -m pytest -q tests/test_gui.py`; restore the previous environment value after the checks. Use real extended paths on Windows, not simlong. On POSIX, the plugin's tests/test_paths.py exclusion is intentional: that file tests the real unpatched path functions and is covered by the normal run.

All applicable checks must pass before claiming full verification. Skips are expected for Windows-only checks on other systems and for `assets/yamnet.onnx` when the model was not converted yet. If authorized and available, use a verified converted model in a scratch copy to run model checks; never delete the maintainer's existing model. Static-only or restricted environments may prevent checks: report actual commands, exit codes, passed/failed/skipped counts and checks not run. Never label an unexecuted test as passed.

## Fixtures (tests/conftest.py)

- `music_dir`: a tree of small synthetic audio files in several "genres" (`write_track(folder, name, genre,
  size_pad, marker)`); sizes differ so content hashes differ.
- `settings`: `AppSettings` pointing at `tmp_path`, small batches, `prevent_sleep=False`, and
  `cache_key_mode="alnum_and_ascii_dash_only"` so assertions can read keys. Tests of hash keys set the mode
  explicitly; `test_new_installations_identify_files_by_blake3_and_share_identical_copies` checks the default.
- `fake_embedder`, `decoder`: deterministic embeddings per genre without YAMNet, so clustering is predictable.

## GUI tests (tests/test_gui.py)

- The `window` fixture replaces `mw.QMessageBox` with `FakeMessageBox` (non-blocking, records every dialog in
  `FakeMessageBox.log`; use `dialogs(kind)`), replaces `QApplication.quit`, and cleans up running tasks.
- Wait with `qtbot.waitUntil(...)` / `wait_idle(qtbot, w)`, never with fixed sleeps for task completion. For
  layout-dependent checks, process events until the geometry is stable ("settle") before asserting.
- `visible_texts(w)` collects every caption and tooltip; text-rule tests iterate over it (no `&`, no "DB", line
  breaks only after sentences). New widgets are covered automatically if they are children of the window.
- Status bar priorities are tested at every window width and with status bar font sizes 11, 12 and 15 pt.
  Some combinations are physically impossible (11-12 pt at the Windows minimum width): the test accepts the
  physical limit when a font size is forced, as long as both optional labels are hidden. Do not "fix" such a
  test by loosening the general case.
- To check colors, grab the widget (`w.grab().toImage()`) and read pixels; to check icons, compare pixmaps of
  the enabled and disabled states.

## Writing tests

- Every fix gets a regression test named after the behavior (`test_cancel_saves_the_analyzed_files_...`).
- Use realistic, explainable numbers. A status bar test once used an arbitrary "12,941 files"; the maintainer saw
  it in a failing log and thought it came from his own disk. Use obvious placeholders (99,999) with a comment.
- Compare paths in their display form (`display_path`): on Windows scanned paths are extended (`\\?\C:\...`).
- Database tests use `paths` (db path + config path in `tmp_path`) and `fill(db, n)`.
- Schema upgrade tests monkeypatch `cache_db.SCHEMA_VERSION` and `cache_db.SCHEMA_UPGRADES`.
- Bit-exact audio tests compare against librosa 0.11 (a dev dependency only). Keep
  `test_application_does_not_import_librosa_at_run_time` passing: no run-time import of librosa, numba,
  llvmlite, audioread or tensorflow from the modules the application loads.
- When removing obsolete tests, cut them by test name and compare `grep -n "^def test_"` before and after;
  slicing a file between two markers once deleted unrelated backup tests by accident.

## Manual visual checks

Render the window offscreen in both themes and look at the result:

```python
# QT_QPA_PLATFORM=offscreen python this_script.py   (with src on sys.path)
from PySide6.QtWidgets import QApplication
app = QApplication([])
from audio_similarity_grouper.settings import AppSettings
from audio_similarity_grouper.gui.main_window import MainWindow
# Use a temporary settings file or an isolated scratch directory, never the user's settings.
from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as temp_dir:
    settings_path = Path(temp_dir) / "settings.json"
    for theme in ("Light", "Dark"):
        w = MainWindow(AppSettings(theme=theme, show_tray_icon=False), settings_path)
        w.resize(1260, 900)
        w.show()
        app.processEvents()
        w.grab().save(f"{theme.lower()}.png")
        w.close()
        app.processEvents()
```

Screenshots in `Images/` (`screenshot.png` dark, `screenshot_light.png` light) are refreshed when the visible UI
changes noticeably.
