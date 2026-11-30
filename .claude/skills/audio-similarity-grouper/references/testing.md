# Testing

pytest + pytest-qt, configured in `pytest.ini` (`testpaths = tests`, `pythonpath = src`, `-p no:anyio`,
warning filters for audioread). `tests/conftest.py` forces `QT_QPA_PLATFORM=offscreen` on Linux/macOS without a
display. On Windows the suite runs with real windows (that is how the maintainer runs it through `build.py`).

## Commands

From the project root:

```bash
python -m pyflakes src tests build.py tools                      # No unused imports, no undefined names.
python -m pytest -q                                              # Full suite (about 2 minutes).
QT_SCALE_FACTOR=1.25 python -m pytest -q tests/test_gui.py       # High-DPI layouts (Windows 125 %).
QT_SCALE_FACTOR=1.5  python -m pytest -q tests/test_gui.py       # High-DPI layouts (Windows 150 %).
PYTHONPATH=.claude/skills/audio-similarity-grouper/scripts \
    python -m pytest -q -p simlong --deselect tests/test_paths.py  # Simulated Windows long paths (Linux/macOS).
```

On Windows (cmd): `python -m pytest`, or `set QT_SCALE_FACTOR=1.5 && python -m pytest tests\test_gui.py`.
All of them must pass before delivering. Skips are expected for Windows-only checks on other systems and for
`assets/yamnet.onnx` when the model was not converted yet (copy a converted model into `assets/` temporarily to
run those tests, then delete it: the model is git-ignored and never goes into the zip).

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
w = MainWindow(AppSettings(theme="Light", show_tray_icon=False), settings_path)
w.resize(1260, 900); w.show(); app.processEvents()
w.grab().save("light.png")
```

Screenshots in `Images/` (`screenshot.png` dark, `screenshot_light.png` light) are refreshed when the visible UI
changes noticeably.
