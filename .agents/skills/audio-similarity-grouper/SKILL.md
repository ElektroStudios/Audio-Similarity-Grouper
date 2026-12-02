---
name: audio-similarity-grouper
description: Maintain Audio Similarity Grouper (Python, PySide6, YAMNet/ONNX, K-Means, SQLite). Use for changes, reviews, bug fixes, tests, UI, audio processing, database, build, documentation and release work in this repository.
---

# Audio Similarity Grouper - maintenance guide

Audio Similarity Grouper is a Windows-first desktop application (it also runs on Linux and macOS from source).
It decodes audio files, computes one YAMNet embedding ("fingerprint") per file, stores the fingerprints in
SQLite, and groups the files into folders (or M3U8 playlists) with K-Means. Auto-K ranks candidate numbers of
folders by Silhouette score.

Read this file before touching the repository. Resolve reference and script paths relative to this skill's own directory, regardless of which agent loaded it. The canonical project-local Codex location is `.agents/skills/audio-similarity-grouper/`; the same skill may be installed elsewhere. The detailed rules live in `references/`:

| File | Read it when |
|------|--------------|
| `references/ui-conventions.md` | You add or change any widget, text, tooltip, icon, color, menu, dialog or log message. |
| `references/testing.md` | You add or change behavior (always), or a test fails. |
| `references/database.md` | You touch `cache_db.py`, file keys, hashes, the config JSON or the schema. |
| `references/build-and-release.md` | You touch `build.py`, dependencies, the ONNX conversion, README, CHANGELOG or packaging/delivery. |
| `references/lessons-learned.md` | Before delivering. It lists mistakes already made once; do not repeat them. |

## Working with the maintainer

- The maintainer is a Windows 10 x64 developer. Explanations and replies go to him **in Spanish**, detailed
  and direct. Everything inside the repository is **in English**: code, identifiers, comments, docstrings, UI
  text, log messages, README, CHANGELOG, commit messages and this skill.
- He builds on Windows with `python build.py` and sends back the build log. Treat every log he sends as a bug
  report: explain the cause first, then fix it. Never blame his machine without evidence.
- Do exactly what each numbered item asks. When an item asks only for an explanation, do not change code for it.
  When an item is ambiguous, make a conservative, reversible interpretation and disclose it; ask only when the missing decision is essential for safe or correct work.
- In an editable checkout, apply the requested changes directly and report the changed files. For an uploaded project or an explicit archive request, deliver a clean whole-project ZIP by default (see `references/build-and-release.md`), or only changed files/patch if requested. Use the available file-delivery mechanism; do not assume any provider-specific tool. Always give a Spanish summary mapping requested items to changes and explanations.
- Treat the supplied archive or working tree as the source of truth for edits. Inspect `git status --short` when Git is available; preserve existing local changes. Do not fetch/pull/reset/clean automatically, switch branches, commit, push or modify the remote without explicit authorization. A remote read-only reference is not permission to change it.
- Explicit task constraints (including static-only edits or a requested deliverable format) override workflow defaults. Repository-specific Python conventions take precedence over unrelated VB.NET/WinForms skills. Detect actual interpreter, platform, dependencies, permissions and available tools; never claim checks that were not executed. Do not install packages, download large models, or start a full build unless appropriate to the authorized task and available environment. Use an isolated environment when possible.
- Never put credentials, API keys, tokens, `secret_key` values or similar secrets anywhere in the repository,
  the skill, logs or examples. The application does not need any (it works fully offline after the build).

## Repository layout

```
build.py                  One-click build: deps, ONNX conversion, tests, PyInstaller, Qt pruning, self-test.
pytest.ini                testpaths = tests, pythonpath = src, warning filters.
requirements.txt          Run-time dependencies (python src/main.py).
requirements-dev.txt      Tests + ONNX conversion (tensorflow, kagglehub, tf2onnx, onnx, librosa, pytest-qt...).
assets/                   app_icon.ico; yamnet.onnx + yamnet.onnx.json are created by build.py (git-ignored).
src/main.py               Entry point (also handles --self-test <report.json>).
src/audio_similarity_grouper/
    app.py                QApplication setup, icon, single instance, theme, main window.
    settings.py           AppSettings dataclass, defaults, JSON load/save, app_base_dir(), resolved().
    paths.py              Windows long paths: to_extended_path/to_standard_path, io_path, display_path/_text.
    scanner.py            Folder scan, extension filters, excluded folder names.
    audio.py              Decoding (soundfile / FFmpeg), resampling (soxr), silence trim, inference engines.
    naming.py             File identification keys (names or content hashes), key resolution, collisions.
    cache_db.py           SQLite fingerprint database: schema versions, consistency, backups, prune, rekey.
    clustering.py         Normalization, K-Means, Auto-K with bounded-memory Silhouette.
    output.py             Writing folders (copy/move/link) or M3U8 playlists.
    tasks.py              Headless pipeline: analyze / autok / group / rekey, TaskContext, issues, progress.
    formatting.py         Number/byte/ETA formatting, sentence_lines(), single_line(), format_counter().
    platform_utils.py     Windows-only helpers (taskbar progress, sleep prevention, title bar theme, memory).
    selftest.py           Headless checks run by the built executable.
    gui/main_window.py    MainWindow: menus, toolbar, status bar, task orchestration, dialogs.
    gui/pages.py          Tab pages and panels (Main, Results and Inspector, Settings, Advanced).
    gui/widgets.py        LogView, ElidedLabel, ItemViewTooltipFilter, table items, dialogs.
    gui/themes.py         DARK/LIGHT color dicts, palette, QSS.
    gui/icons.py          Vector icons painted with QPainter, IconProvider, checked badge, indicators.
    gui/worker.py         QThread worker wrapping tasks.execute_task.
tests/                    pytest + pytest-qt (offscreen). conftest.py has the shared fixtures.
tools/convert_yamnet_to_onnx.py   TensorFlow -> ONNX conversion and verification.
Docs/CHANGELOG.md, Images/ (screenshots, App.ico), README.md, LICENSE
.agents/skills/audio-similarity-grouper/   This skill (scripts/simlong.py simulates long paths on POSIX).
```

`app_base_dir()` is the folder next to the executable when frozen, and the project root (the folder that
contains `src`) when running from source. Settings, the default database and `assets/` live there.

## Core rules (short version)

1. **English everywhere in the repo; Spanish to the maintainer.**
2. **UI text**: no `&` in visible captions (use "and"), never "DB" (write "database"), "files" never "songs",
   "decibels" never "dB", one idea per sentence. Line breaks only between sentences and only in texts longer
   than 90 characters: always build multi-sentence texts with `sentence_lines()`. Never wrap by width.
3. **Activity log**: one line per message (`LogView.append` applies `single_line`). Counters use
   `format_counter(done, total, aligned=True)` so columns line up. Prefix with a tag: `[DATABASE]`, `[ERROR]`...
4. **Paths**: user input goes through `resolve_user_path`/`AppSettings.resolved()` (relative paths are relative
   to `app_base_dir()`); file system access goes through `io_path` once per root; anything shown to the user or
   written to M3U8 goes through `display_path`/`display_text`. Never compare an extended path with a standard
   one; never call `.resolve()` per file in the scanner.
5. **Database**: change the schema only through `SCHEMA_VERSION` + `SCHEMA_UPGRADES` in `cache_db.py`, with a
   test that upgrades a database of the previous version. Never write compatibility code for databases that
   this application did not create. Key mode identifiers (for example `alnum_and_ascii_dash_only`) are stored
   in files: never rename them.
6. **Default file key is BLAKE3**; content hashes are the standard algorithms (CRC-32 is IEEE 802.3, the zlib
   value). Identical copies share one key and are analyzed once.
7. **Tests first-class**: every behavior change gets a test; verify the full suite, GUI scale factors 1.25 and 1.5, and simulated long paths on Linux/macOS (real extended paths on Windows). Use realistic numbers in test data. If a check cannot run, report it as not run with the reason; never weaken tests to simulate success.
8. **No TensorFlow or librosa in the default ONNX runtime or frozen application.** Preserve the explicitly supported optional TensorFlow inference engine for source execution, using lazy imports; librosa is only the bit-exact reference in tests. `test_application_does_not_import_librosa_at_run_time` guards the default import graph.
9. **CHANGELOG**: the maintainer decides when a new version starts. Until he asks for one, fold changes into the
   current entry (marked `*(current)*`). A new entry means bumping `APP_VERSION` in the same change.
10. **Verify before delivering**: pyflakes, full test runs, look at screenshots of changed UI (both themes),
    and re-read every requested item against the diff.

## Standard workflow for a change

1. Read the relevant module(s) and their tests. Search for every caller (for example `rg`, `grep` or an equivalent search tool) before renaming anything.
2. Make the change in `src/`. Keep functions small and typed; dataclasses for settings and reports.
3. Add or update tests in `tests/`. When deleting tests, list the test names before and after
   (`grep -n "^def test_" file`) and confirm only the intended ones disappeared.
4. Run the checks from `references/testing.md` (pyflakes, full suite, scale factors, simulated long paths).
5. For UI changes: render both themes offscreen (`widget.grab().save(...)`) and look at the image.
6. Update README features and the CHANGELOG entry when behavior visible to users changes.
7. Deliver in the requested format (direct edits, ZIP or patch) and reply in Spanish item by item, with the exact verification results and any limitations. Never claim a Windows build, native behavior or real-model test from a different or mocked environment.
