# UI conventions

The interface is PySide6 (Qt 6) with the Fusion style, a `QPalette` and a QSS sheet built from the color
dictionaries in `gui/themes.py`. Both themes (Dark and Light, plus "System") must look right; check both.

## Text

- English, sentence case for help texts, Title Case for buttons, menu items, group box titles and dialog titles.
- Never use `&` as a visible "and". Accelerators (`&File`) are fine in menus; the test
  `test_no_ampersands_no_db_abbreviation_and_line_breaks_only_after_sentences` checks every visible caption.
- Never write "DB" in the UI: "database". "files", never "songs" (the app groups any audio). "decibels", not "dB".
- Do not mention things the user cannot see or does not need ("original script", internal module names).
- Line breaks: **only after the end of a sentence**, and only when the paragraph is longer than 90 characters.
  Use `formatting.sentence_lines(text)` for labels, tooltips, banners and message boxes
  (`help_label()`, `warning_banner()`, `show_error()`, `show_info()` already call it). Never use
  `textwrap` or a fixed width: it breaks sentences in the middle (this was rejected by the maintainer).
- Tooltips go through `widgets.format_tooltip()`. Every input widget needs a tooltip
  (`test_every_input_widget_has_a_tooltip`). Do not add tooltips that only restate the obvious; the maintainer
  asked to remove the activity log tooltip for that reason.
- Numbers shown to users use thousands separators (`format_int`), sizes use `format_byte_size` (Windows
  `StrFormatByteSizeEx` when available), ETAs use `format_eta`.

## Activity log (`widgets.LogView`)

- Every message is one line: `LogView.append` passes the text through `single_line()`. A caller that has a
  multi-line explanation must still log a single line (the message box can be multi-line).
- Levels: `info`, `ok`, `warn`, `error` (colors in `themes.LOG_COLORS`). Tag messages: `[DATABASE]`,
  `[ERROR]`, `[CANCELLED]`, `[AUTO-K]`...
- Progress counters: `format_counter(done, total, aligned=True)` pads `done` to the width of `total` so the
  columns align. Auto-K lines pad K too.
- Paths in log text go through `display_text()` (TaskContext already wraps its log function).

## Layout and panels

- Main tab panel order: Output Folders first, then Audio Analysis, as the maintainer arranged them. Do not
  reorder panels or rename tabs without being asked (`test_panel_order_and_titles`).
- "File Types and Filters": extension check boxes sorted alphabetically left to right, `EXTENSION_COLUMNS = 8`.
  Types decoded through FFmpeg carry the dynamic property `needsFfmpeg="true"` and use the theme color
  `dim_text` (Dark `#8B9198`, Light `#7D8590`). In Light, `muted` (`#59626D`) was too close to the text
  color, which is why `dim_text` exists. Verify by grabbing the widget and reading pixel colors, not by eye only.
- The minimum window width must keep Pause and Cancel visible (`test_minimum_width_keeps_pause_and_cancel_visible`).

## Input validation

- Text boxes that become part of a file or folder name (the cluster folder prefix) use `FolderNameValidator`, which
  silently drops the characters Windows does not allow (`< > : " / \ | ? *` and control characters) whether typed
  or pasted. `AppSettings.validate()` checks the same rule with `has_invalid_folder_name_chars` for settings files.

## Buttons, icons and colors

- Icons are vector drawings in `gui/icons.py` (`draw(name, painter, color)`), created through
  `IconProvider.get(name, checked=False)`; the default icon color comes from the theme (`icon`).
- Colored buttons (`objectName` in `COLORED_BUTTONS`: `primaryButton`, `pauseButton`, `resumeButton`,
  `cancelButton`) get **white** icons with an explicit disabled pixmap (`icons.on_colored_button`), otherwise
  the icon disappears into the background. Semantic colors: AMBER `#D99510` (pause), GREEN `#2EA043`
  (resume/success), RED `#D64C44` (cancel/error).
- The All-in-One (primary) button keeps its original disabled look (`button_pressed` background, accent border);
  `test_all_in_one_keeps_its_original_disabled_look` guards it.
- Checkable menu actions that have an icon: Qt draws no check mark next to icons, so the checked state is shown
  with a green check badge drawn into the icon (`make_icon(..., checked=True)`, `_draw_checked_badge`).
- New icons: add a branch to `draw()`, keep the 24x24 design grid, test them in both themes and when disabled.

## Status bar

- Labels: state, database, memory usage, FFmpeg (essential) and audio settings, last backup (optional).
- When the bar is too narrow, optional labels are hidden **by measuring** the real widths (`_fit_status_bar`),
  hiding `lbl_audio` first, then `lbl_backup`; they are restored in strict priority order (backup before audio),
  one at a time. Do not compute widths from font metrics by hand.
- Labels that may be cut use `ElidedLabel`, whose minimum width includes the width of "…".
- Fit is re-run from `resizeEvent` and after text changes (`_schedule_status_fit`).

## Item views and tooltips

- Item views (tables, lists) install `ItemViewTooltipFilter`: without it the widget tooltip and the per-item
  tooltips fight and the tooltip flickers. Tables that need explanations use **per-cell** tooltips
  (`AUTOK_COLUMN_TIPS`), not a table-wide tooltip.
- Numeric columns use `NumericTableItem` so sorting is numeric.
- Cluster Explorer file table (`tbl_files`): File, Size, Confidence, Closest Other Folder, sorted by confidence
  ascending so the borderline files come first. Confidence comes from `clustering.assignment_confidence`
  (1 - d_own^2 / d_next^2 from the K-Means distances) and is stored per file in `ClusterAssignment.fits`, parallel
  to `clusters` (it survives Preview -> write, because copy/move keeps the same order). Assignments without fits
  show "—" and sort last.

## Dialogs

- Message boxes are created through the window helpers (`show_error`, `show_info`, `ask_choice`,
  `confirm_*`) so tests can replace `QMessageBox` with `FakeMessageBox`.
- Destructive actions (reset, prune, key conversion, schema upgrade) make a safety backup first
  (`_make_pre_destructive_backup`) and abort if it fails.

## Inference engine option

The engine combo is filled from `INFERENCE_ENGINE_LABELS`. The built application excludes TensorFlow (about
1.4 GB and 12,000 files), so when `tensorflow_available()` is false the TensorFlow entry gets
" (not included in this version)" appended and is disabled, and a stored "tensorflow" setting falls back to
"auto". The entry exists for running from source without the ONNX model.
