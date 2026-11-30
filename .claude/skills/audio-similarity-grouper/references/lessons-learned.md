# Lessons learned

Each entry is a real mistake or a correction the maintainer had to ask for. Check the list before delivering.

## Process

- **Arbitrary numbers in tests leak into the maintainer's logs.** A failing test that printed "12,941 files"
  made him think the app had scanned his disk. Use obvious placeholders (99,999) and comment why.
- **Cutting text between two markers deletes what lies between.** Removing legacy tests by slicing from one test
  to "the next one I remembered" deleted backup, vacuum and prune tests. Compare `grep -n "^def test_"` before
  and after every bulk edit of a test file.
- **Do not reintroduce something the maintainer reverted.** The All-in-One button's disabled look was changed
  once and he asked to restore it; there is now a test for it.
- **"Explain" means explain.** Items that ask why something is the way it is get an answer in the reply, not a
  code change.
- **Remove features he calls unnecessary completely**, including tests, docs, labels and comments (the old CLI
  database compatibility was removed from code, tests, README, CHANGELOG and every UI string).
- **Use the tools he would use to verify.** He verified CRC-32 against his own VB.NET code and a real file;
  hashes must be the standard algorithms, with test vectors.

## Windows specifics (the build runs on Windows 10 x64)

- Scanned paths become extended paths (`\\?\C:\...`). Tests and UI must compare and show `display_path` forms.
  Run the simulated long-path suite (`scripts/simlong.py`) to catch leaks on Linux.
- Window minimum widths and DPI scaling differ from the offscreen platform: some layouts are physically
  impossible at 11-12 pt in the Windows minimum width. Measure real widget widths; do not assume font metrics.
- Status bar: hide optional labels by measuring, restore in strict priority order, one label per pass. A bug
  restored the audio label before the backup label.
- `ElidedLabel` minimum width must include the ellipsis, or the last digits of figures are cut.
- Flaky GUI timing on Windows: wait for conditions (`waitUntil`, settle loops), never fixed sleeps.
- The Windows clock can return the same microsecond (and the same `time.time()`) for consecutive calls. Anything
  named or ordered by timestamp (backups) must stay unique and ordered without relying on the clock advancing:
  `backup_database` numbers same-tick names monotonically and forces strictly increasing mtimes. It failed on
  AppVeyor, never on the maintainer's PC: test such code with a frozen clock.

## UI

- Width-based wrapping (textwrap at 80 or 115 columns) broke sentences in the middle: only `sentence_lines`.
- Multi-line log messages were rejected: the log is single-line.
- Icons on colored buttons must be white, with an explicit disabled pixmap.
- Checkable menu items with icons show no check mark: draw the check badge into the icon.
- A table-wide tooltip plus cells without tooltips makes tooltips flicker and vanish: per-cell tooltips and
  `ItemViewTooltipFilter`.
- Light theme colors need their own values: a "dimmer" text that works in Dark can be indistinguishable in
  Light. Measure rendered pixel colors in both themes.

## Data and model

- Hash keys with `#size` disambiguation caused re-analysis when an identical copy was added: content-hash modes
  use shared keys. Statistics count unique keys, not files.
- `refresh_status_bar` once ignored relative database paths: always go through `AppSettings.resolved()` /
  `effective_cache_db_path`.
- The ONNX conversion of the real Kaggle model needs frozen variables; test conversion changes against the real
  model, not only a toy graph.
- Keep TensorFlow and librosa out of the run-time import graph; the frozen app does not contain them.
