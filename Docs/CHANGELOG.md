# Audio Similarity Grouper Change Log 📋

## v1.0.2 *(current)* 🆕

#### 🌟 Improvements

 - Reduced build dependencies to PySide6 Essentials. Made compact packaging the default for Windows x64 onedir builds (`--no-compact` selects conventional packaging) with a model-specific ONNX Runtime wheel and validated SciPy/scikit-learn module exclusions, without modifying YAMNet or the clustering algorithms. The build reports deployment sizes and validates the reduced runtime against the official runtime's embeddings.
 - Remove unused scientific-library build files and scikit-learn example/test data from onedir deployments, and explicitly report whether compact runtime and scientific exclusions are enabled.

 - Further reduce native scientific dependencies by deferring unused SciPy HiGHS imports and unrelated scikit-learn clustering estimators in validated, private staging copies. Compare clustering results against the original wheels and remove only native extensions belonging to validated exclusions.
 - Deduplicate verified MSVC wheel aliases when no early native dependency needs the root copy. Preserve the canonical runtime and wheel-local DLL, and preload the retained alias inside the application process when required.
 - Prune unused Qt image-format plugins and PySide6 build-tool SBOMs in compact deployments, retaining runtime metadata and license notices.
 - Reuse the previously verified ONNX Runtime wheel without changing its cache key, model or inference configuration.

## v1.0.1

#### 🌟 Improvements

 - Cluster Explorer: new **Confidence** column that shows how clearly each file belongs to its folder (0 % means it is exactly halfway between its folder and the closest other one, 100 % means it sits right at the center of its folder), and a **Closest Other Folder** column. The files closest to another folder are listed first, so the borderline files can be checked (and played) before anything is written to disk with Preview.
 - The folder results CSV export includes the confidence and the closest other folder of every file.

## v1.0.0

#### 🚀 Initial release

Desktop application (PySide6 / Qt 6) that groups audio files into folders of files that sound alike, using Google's YAMNet neural network and K-Means clustering.

#### 🌟 Highlights

 - Full graphical interface: Main, Results and Inspector, Settings and Advanced tabs; menus with accelerators and keyboard shortcuts; toolbar; status bar; dark and light themes (including the Windows title bar); system tray icon; progress on the Windows taskbar button.
 - YAMNet inference on **ONNX Runtime**. The ONNX model is converted from the official TensorFlow model by `build.py` and verified against it (cosine similarity 1.0). TensorFlow is no longer bundled: the application folder went from about 1.7 GB and 12,000 files to a few hundred MB.
 - Audio decoding and silence trimming **bit for bit** identical to librosa 0.11, the reference implementation (verified across 15 formats), without needing librosa (and the numba/llvmlite compiler it pulls in) at run time.
 - Low memory use: the model is loaded once for the whole session in a single inference thread; decoding converts to mono on the fly; silence trimming works in small blocks (instead of a temporary matrix of about 150 MB for a 10-minute song); Silhouette scoring uses a bounded working memory.
 - Auto-K with a configurable range (minimum, maximum, step), a faster approximate engine and a slower, more reliable one, a ranking table and a recommendation.
 - Selectable file identification key: content hash (BLAKE3 by default; CRC-32, MD5, SHA-1, SHA-256, SHA-512, BLAKE2b and XXH3-128) with remembered hashes and shared fingerprints for identical copies, or file name without extension, file name with extension or full path. Changing it converts the existing database without analyzing again.
 - Relative paths and environment variables in every path field, and Windows long paths (beyond 260 characters) without changing any Windows setting.
 - Grouping and Auto-K only load the fingerprints of the selected input folder, even from a database shared by several folders.
 - Preview (dry run), Cluster Explorer, Problem Files report, CSV exports.
 - Automatic and manual database backups, restore, verification, compaction and pruning.
 - Versioned database schema: future versions of the application upgrade existing databases in place (after a safety backup), and databases created by a newer version are refused instead of being damaged.
 - Safe shutdown that saves all progress, folder locks against accidental deletion while a task runs, sleep prevention and actions when finished.
 - Live memory meter and peak memory per task in the activity log.
 - Headless self-test mode (`--self-test report.json`) used by `build.py` to verify every built executable.
 - Automated test suite (pytest and pytest-qt).
