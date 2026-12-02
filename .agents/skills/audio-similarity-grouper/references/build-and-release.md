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

To test a frozen build, use a scratch copy of the project and an authorized, verified converted `assets/yamnet.onnx` (+ `.json`). Inspect `build.py` for actual platform support and prompts first. On Linux/macOS, run only the supported native build or equivalent PyInstaller step: PyInstaller does not cross-compile a Windows executable. Do not bypass failing tests by answering "Build anyway?" automatically. Never leave the model or `dist/` in the delivered project. Report the OS, interpreter, commands, actual exit codes, test counts and whether the frozen executable's self-test was executed. Detect tools and dependencies instead of assuming they are installed; do not change the maintainer's global environment. Use existing dependency pins and an isolated environment where practical. Respect explicit static-only requests.

## Historical memory and size measurements (keep README consistent with verified results)

- Peak memory with default settings is about 760 MB; README asks for "About 1.20 GB of free memory".
- The optional ONNX Runtime CPU arena reservation (`reserve_inference_memory`) saves about 315 MB at about 15 %
  speed; fingerprints are bit-identical either way in the recorded measurements. Treat these and the previous figures as historical baselines, not guarantees; remeasure before changing published performance claims.

## README.md (English, maintainer's template)

- Keep the template: the HTML comment with project tags, centered logo and title, the tagline, and the emoji
  section headers (Introduction, Motivation, Screenshots, Videos, Features, Limitations, Requirements, Getting
  Started, Building from source, Running the tests, Change Log, Credits, Contributing, Beyond Contribution,
  Disclaimer). Change content, not the structure.
- Features are grouped (Analysis, Grouping, Database, Interface) and must match the code exactly (defaults,
  algorithm lists, numbers). Do not mention the old command-line script or any compatibility with it.
- Commands use Windows syntax (`python src\main.py`, `python tools\convert_yamnet_to_onnx.py --output
  assets\yamnet.onnx`).
- Preserve the existing README credits, including historical co-authorship attribution. Do not replace it with the current agent or invent new credits unless requested.

## Docs/CHANGELOG.md

- Format: `## vX.Y.Z *(current)* 🆕`, then `#### 🚀 ...` / `#### 🌟 Highlights` sections with ` - ` bullets.
- Fold changes into the entry marked `*(current)*` until the maintainer asks for a new version (he asked for
  v1.0.1 after committing v1.0.0). A new entry moves the `*(current)* 🆕` marker to it and bumps `APP_VERSION` in
  `src/audio_similarity_grouper/__init__.py` in the same change (and anything derived from it).

## Delivery

1. Respect the requested scope and format. In an editable checkout, leave requested changes in the working tree; no automatic commit/push. If a project archive is requested, deliver the whole project by default, unless the maintainer requests only changed files or a patch.
2. For ZIP delivery, stage a clean copy: exclude `__pycache__`, `.pytest_cache`, `build/`, `dist/`, `*.spec`, local settings JSON, databases, backups, `assets/yamnet.onnx*`, virtual environments, `.git` internals and secrets. Preserve required source files, resources, documentation, tests, configuration and existing project skills. Do not remove files from the user's working tree to clean the archive.
3. Zip the staged project folder as `AudioSimilarityGrouper.zip` with the folder at the root of the archive (`AudioSimilarityGrouper/README.md`, `AudioSimilarityGrouper/src/...`, `AudioSimilarityGrouper/.agents/...` when present). Preserve existing `.claude/` tracked project content if present; omit private notes and local secrets. Check the archive's paths and integrity before delivery.
4. Provide the archive using the agent's available file delivery mechanism, or report its location in the workspace. Reply in Spanish, one short section per requested item, explanations where asked, and actual verification (test counts, scale factors, long paths, frozen build if done). State what was not run and why.
