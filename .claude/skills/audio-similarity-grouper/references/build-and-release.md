# Build, documentation and delivery

## build.py (run on Windows by the maintainer: `py build.py`)

Settings are constants at the top of the file (`ENTRY_SCRIPT = "src/main.py"`, `BUILD_ONEFILE`,
`RUN_TESTS_BEFORE_BUILD`, `BUNDLE_TENSORFLOW = "auto"`, package lists...). Steps:

1. Check Python (3.10 or newer, 64-bit recommended; 3.11-3.12 are the safest for TensorFlow wheels).
2. Reuse uv on PATH or the temporary cached executable; on Windows x64, download the pinned official
   binary and verify its SHA-256 automatically if missing. Use `uv run --no-project --isolated`
   with the selected interpreter and `--no-python-downloads`. Do not install packages into global Python,
   create a repository venv, modify the global PATH or use persistent build-tool directories in AppData.
3. Copy the application, assets, tests and conversion script into a unique working directory under
   the system temporary directory. Generate a fallback icon there only if needed.
4. YAMNet to ONNX: `tools/convert_yamnet_to_onnx.py` downloads the official model through kagglehub,
   **freezes the variables first** (`convert_variables_to_constants_v2(..., lower_control_flow=False,
   aggressive_inlining=True)`), converts the GraphDef with tf2onnx at opset 17, rejects models with more than
   one input, and verifies against TensorFlow (relative difference <= 1e-3, cosine >= 0.99999). Without
   freezing, the real Kaggle model produced 27 extra inputs. Prefer the verified model explicitly selected
   with `--model-from`, then the previous onedir release, then a verified source model or the model cache
   in TEMP. Verify the SHA-256 of both the model and metadata against the packaged onedir copies. Cache
   newly verified ONNX and metadata in TEMP, keyed by converter contents and model ID. Conversion has
   its own dependency environment. A normal build never creates the model in the checkout. Preserve the
   original `BUNDLE_TENSORFLOW = "auto"` fallback policy and warn if the ONNX model is unavailable.
   The explicit `--prepare-model` command exports a
   source runtime asset; `--run-source` runs the application with isolated runtime dependencies.
5. Tests (`python -m pytest`, offscreen, in the staged project) share the packaging environment to test the
   same dependency versions. The existing "Build anyway?" prompt remains; never bypass failed tests in CI.
   `--test-only` runs without conversion or PyInstaller. `--test-only --coverage` explicitly creates
   `coverage.xml` for SonarQube. Test intermediates are temporary and pytest's checkout cache is disabled.
6. PyInstaller `--onedir --windowed`, `--paths src`, `--collect-submodules audio_similarity_grouper`, hidden
   imports `soxr`, `soundfile`, `blake3`, `xxhash`, the ONNX model as data, `--copy-metadata` for the libraries
   shown in About and Check Dependencies, and `--exclude-module` for TensorFlow, librosa, numba, llvmlite,
   matplotlib, unused Qt modules and similar. After compiling, unused Qt files (virtual keyboard, Qt Quick/QML,
   Qt PDF, software OpenGL, translations) are pruned. On Windows, inspect PE imports (including delay-load)
   in both native DLL layouts and retain dependencies needed by other binaries; remove redundant root
   OpenBLAS DLLs only when SHA-256-identical to their wheel-local copies and not required outside NumPy/SciPy.
   A Windows runtime hook registers both wheel DLL directories. Resolve the latest compatible versions
   using the original requirements and print actual package versions. Use explicit temporary work, spec and dist directories.
   If native DLL inspection is inconclusive, skip optional pruning and retain the files. Report the
   distribution size for information only; never reject a build based on its size. Do not introduce
   new package version constraints or build-blocking policies without explicit maintainer approval.
   Typical historical result on Windows: about 237 MiB, about 710 files.
7. Self-test the staged executable with `--self-test report.json` (Qt, main window, decoding, trimming,
   inference, clustering, SQLite, hash test vectors and memory). Publish only after validation. The
   previous output survives compilation and copy failures. Use a temporary candidate on the destination
   volume for publication, since TEMP and the checkout may be on different drives.

All explicit tool caches are under `%TEMP%\AudioSimilarityGrouper` (or the system temporary directory on
other platforms), including uv, PyInstaller, KaggleHub, models and Numba. Keep reusable caches there;
remove the unique workspace after each build. Do not delete old external caches or application data
without the maintainer's permission. The published release in `dist/` is the intended persistent output.
AppVeyor uses CMD for native process execution and caches TEMP paths. GitHub Actions uses `--test-only
--coverage` without installing dependencies into the system Python. Neither pipeline needs a separate
uv installer step.

`requirements.txt` is the source of runtime package requirements. `requirements-dev.txt` remains the
full development list for manual use; `build.py` selects only the groups needed for each phase.
Add new runtime dependencies to `requirements.txt`, hidden imports if PyInstaller cannot see them,
and `METADATA_PACKAGES` if shown in the UI. Verify a new dependency in a frozen build.

To test a frozen build, use a scratch copy of the project and an authorized, verified converted `assets/yamnet.onnx` (+ `.json`). Inspect `build.py` for actual platform support and prompts first. On Linux/macOS, run only the supported native build or equivalent PyInstaller step: PyInstaller does not cross-compile a Windows executable. Do not bypass failing tests by answering "Build anyway?" automatically. Never leave the model or `dist/` in the delivered project. Report the OS, interpreter, commands, actual exit codes, test counts and whether the frozen executable's self-test was executed. Detect tools and dependencies instead of assuming they are installed; do not change the maintainer's global environment. Preserve the original dependency ranges and use an isolated environment where practical. Respect explicit static-only requests.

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
- Commands use Windows syntax (`py build.py`, `py build.py --prepare-model`, `py build.py --run-source`,
  `py build.py --test-only`).
- Preserve the existing README credits, including historical co-authorship attribution. Do not replace it with the current agent or invent new credits unless requested.

## Docs/CHANGELOG.md

- Format: `## vX.Y.Z *(current)* 🆕`, then `#### 🚀 ...` / `#### 🌟 Highlights` sections with ` - ` bullets.
- Fold changes into the entry marked `*(current)*` until the maintainer asks for a new version (he asked for
  v1.0.1 after committing v1.0.0). A new entry moves the `*(current)* 🆕` marker to it and bumps `APP_VERSION` in
  `src/audio_similarity_grouper/__init__.py` in the same change (and anything derived from it).

## Delivery

1. Respect the requested scope and format. In an editable checkout, leave requested changes in the working tree; no automatic commit/push. If a project archive is requested, deliver the whole project by default, unless the maintainer requests only changed files or a patch.
2. For ZIP delivery, stage a clean copy: exclude `__pycache__`, `.pytest_cache`, `build/`, `dist/`, `*.spec`, local settings JSON, databases, backups, `assets/yamnet.onnx*`, virtual environments, `.git` internals and secrets. Preserve required source files, resources, documentation, tests, configuration and existing project skills. Do not remove files from the user's working tree to clean the archive.
3. Zip the staged project folder as `AudioSimilarityGrouper.zip` with the folder at the root of the archive (`AudioSimilarityGrouper/README.md`, `AudioSimilarityGrouper/src/...`, `.agents/...` when present). Preserve existing `.claude/` tracked project content if present; omit private notes and local secrets. Check the archive's paths and integrity before delivery.
4. Provide the archive using the agent's available file delivery mechanism, or report its location in the workspace. Reply in Spanish, one short section per requested item, explanations where asked, and actual verification (test counts, scale factors, long paths, frozen build if done). State what was not run and why.
