# Build, documentation and delivery

## build.py (run on Windows by the maintainer: `python build.py`)

Settings are constants at the top of the file (`ENTRY_SCRIPT = "src/main.py"`, `BUILD_ONEFILE`,
`RUN_TESTS_BEFORE_BUILD`, `BUNDLE_TENSORFLOW = "auto"`, package lists...). Steps:

1. Check Python (3.10 or newer; 3.11-3.12 are the safest for TensorFlow wheels).
2. Dependencies: install **only what is missing** (`ensure_packages`). Optional groups (conversion, tests) are
   installed with the already installed `numpy`, `protobuf` and `tensorflow` versions pinned
   (`PROTECTED_PACKAGES`, `installed_pins`), so installing test tools never upgrades or downgrades them.
3. Application icon (`assets/app_icon.ico`, or a generated fallback).
4. YAMNet to ONNX, once: `tools/convert_yamnet_to_onnx.py` downloads the official model through kagglehub,
   **freezes the variables first** (`convert_variables_to_constants_v2(..., lower_control_flow=False,
   aggressive_inlining=True)`), converts the GraphDef with tf2onnx at opset 17, rejects models with more than
   one input, and verifies against TensorFlow (relative difference <= 1e-3, cosine >= 0.99999). Without
   freezing, the real Kaggle model produced 27 extra inputs. The result and its `.json` metadata go to
   `assets/` and are reused while the model id and the metadata match.
5. Tests (`python -m pytest`, offscreen, from the project root). On failure: "Build anyway?" prompt.
6. PyInstaller `--onedir --windowed`, `--paths src`, `--collect-submodules audio_similarity_grouper`, hidden
   imports `soxr`, `soundfile`, `blake3`, `xxhash`, the ONNX model as data, `--copy-metadata` for the libraries
   shown in About and Check Dependencies, and `--exclude-module` for TensorFlow, librosa, numba, llvmlite,
   matplotlib, unused Qt modules and similar. After compiling, unused Qt files (virtual keyboard, Qt Quick/QML,
   Qt PDF, software OpenGL, translations) are pruned (`PRUNE_QT_PATTERNS`).
   Typical result on Windows: about 250 MB, about 700 files, without TensorFlow.
7. Self-test: `dist\AudioSimilarityGrouper\AudioSimilarityGrouper.exe --self-test report.json` checks Qt, the main
   window, decoding, trimming, inference, clustering, SQLite, hash test vectors and memory, headless.

Paths in `build.py` are relative to `ROOT` (the project root); it adds `ROOT / "src"` to `sys.path` when it
imports application modules. Any new run-time dependency must be added to `requirements.txt`,
`RUNTIME_PACKAGES`, the hidden imports if PyInstaller cannot see it, and `METADATA_PACKAGES` if its version is
shown in the UI. Verify a new dependency in a frozen build: if it is missing, the self-test fails.

To test a frozen build in a Linux sandbox, copy the project to a scratch folder, put a converted
`assets/yamnet.onnx` (+ `.json`) there and run `python build.py` (or the PyInstaller step) in that copy; never
leave the model or `dist/` in the delivered project.

## Memory and size facts (keep README consistent with them)

- Peak memory with default settings is about 760 MB; README asks for "About 1.20 GB of free memory".
- The optional ONNX Runtime CPU arena reservation (`reserve_inference_memory`) saves about 315 MB at about 15 %
  speed; fingerprints are bit-identical either way.

## README.md (English, maintainer's template)

- Keep the template: the HTML comment with project tags, centered logo and title, the tagline, and the emoji
  section headers (Introduction, Motivation, Screenshots, Videos, Features, Limitations, Requirements, Getting
  Started, Building from source, Running the tests, Change Log, Credits, Contributing, Beyond Contribution,
  Disclaimer). Change content, not the structure.
- Features are grouped (Analysis, Grouping, Database, Interface) and must match the code exactly (defaults,
  algorithm lists, numbers). Do not mention the old command-line script or any compatibility with it.
- Commands use Windows syntax (`python src\main.py`, `python tools\convert_yamnet_to_onnx.py --output
  assets\yamnet.onnx`).
- Credits list Claude Opus 5.5 as co-author with the maintainer.

## Docs/CHANGELOG.md

- Format: `## vX.Y.Z *(current)* 🆕`, then `#### 🚀 ...` / `#### 🌟 Highlights` sections with ` - ` bullets.
- Fold changes into the entry marked `*(current)*` until the maintainer asks for a new version (he asked for
  v1.0.1 after committing v1.0.0). A new entry moves the `*(current)* 🆕` marker to it and bumps `APP_VERSION` in
  `src/audio_similarity_grouper/__init__.py` in the same change (and anything derived from it).

## Delivery

1. Clean: no `__pycache__`, `.pytest_cache`, `build/`, `dist/`, `*.spec`, settings JSON, databases, backups,
   `assets/yamnet.onnx*`.
2. Zip the project folder as `AudioSimilarityGrouper.zip` with the folder at the root of the archive
   (`AudioSimilarityGrouper/README.md`, `AudioSimilarityGrouper/src/...`, `AudioSimilarityGrouper/.claude/...`).
3. Send the zip and reply in Spanish: one short section per requested item, explanations where asked, and how it
   was verified (test counts, scale factors, long paths, frozen build if done).
