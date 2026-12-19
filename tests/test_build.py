"""Regression tests for the isolated build driver (no network or heavy imports)."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
# Load the actual build driver, not a third-party package named 'build'.
spec = importlib.util.spec_from_file_location("asg_build_driver", ROOT / "build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache"
        self.work = self.root / "work"

    def write_model(self, file, model_id="test", cosine=1.0, diff=0.00001):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"mock verified ONNX")
        file.with_name(build.MODEL_METADATA).write_text(json.dumps({
            "source_model_id": model_id, "max_rel_diff": diff, "min_cosine": cosine}), encoding="utf-8")
        return file

    def test_scientific_build_data_cleanup_is_scoped_and_preserves_runtime_files(self):
        bundle = self.root / "bundle"
        internal = bundle / "_internal"
        remove = ("sklearn/cluster/_k_means_lloyd.cp311-win_amd64.lib",
                  "sklearn/cluster/_k_means_lloyd.pyx", "sklearn/cluster/meson.build",
                  "sklearn/datasets/data/iris.csv", "sklearn/datasets/descr/iris.rst",
                  "sklearn/datasets/images/flower.jpg",
                  "sklearn/datasets/tests/data/openml/id_1/data.arff.gz",
                  "scipy/linalg/example.pxd", "numpy/example.h")
        keep = ("sklearn/cluster/_k_means_lloyd.cp311-win_amd64.pyd",
                "sklearn/datasets/_svmlight_format_fast.cp311-win_amd64.pyd",
                "sklearn/datasets/data/LICENSE.txt", "sklearn/datasets/images/README.txt",
                "sklearn/utils/runtime.dat", "sklearn/utils/unknown.json",
                "sklearn/.libs/vcomp140.dll", "scipy.libs/libscipy_openblas.dll",
                "numpy.libs/libscipy_openblas64.dll", "scikit_learn-1.9.1.dist-info/METADATA",
                "assets/yamnet.onnx", "onnxruntime/capi/onnxruntime.dll", "unrelated/example.lib")
        for name in remove + keep:
            target = internal / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"data")
        build.prune_scientific_build_data(bundle)
        self.assertTrue(all(not (internal / name).exists() for name in remove))
        self.assertTrue(all((internal / name).read_bytes() == b"data" for name in keep))
        build.prune_scientific_build_data(bundle)
        self.assertTrue(all((internal / name).exists() for name in keep))

    def test_build_cache_root_uses_system_temp(self):
        with patch.object(build.tempfile, "gettempdir", return_value=str(self.root)):
            self.assertEqual(build.temporary_build_cache_directory(), self.root / "AudioSimilarityGrouper")

    def test_extended_windows_workspace_paths(self):
        for original, expected in (
            (r"C:\Users\appveyor\Temp\ASG", r"\\?\C:\Users\appveyor\Temp\ASG"),
            (r"\\server\share\Temp\ASG", r"\\?\UNC\server\share\Temp\ASG"),
            (r"\\?\C:\Temp\ASG", r"\\?\C:\Temp\ASG"),
            (r"\\?\UNC\server\share\ASG", r"\\?\UNC\server\share\ASG"),
        ):
            with self.subTest(path=original):
                self.assertEqual(build.windows_extended_path(original), expected)

    @unittest.skipUnless(os.name == "nt", "Requires Windows extended-length paths")
    def test_workspace_removes_real_long_windows_paths(self):
        self.cache.mkdir()
        with build.temporary_build_workspace(self.cache) as work:
            extended = Path(build.windows_extended_path(str(work)))
            deep = extended.joinpath(*(["long-directory-" + "x" * 50] * 6))
            deep.mkdir(parents=True)
            (deep / "file.txt").write_text("test", encoding="utf-8")
            self.assertGreater(len(str(deep)), 260)
        self.assertFalse(work.exists())

    def test_workspace_cleanup_error_does_not_fail_successful_work(self):
        self.cache.mkdir()
        with patch.object(build.tempfile.TemporaryDirectory, "cleanup", side_effect=OSError("synthetic cleanup error")), \
             patch("builtins.print") as output:
            with build.temporary_build_workspace(self.cache) as work:
                self.assertTrue(work.is_dir())
        self.assertIn("Could not remove temporary build workspace", str(output.call_args_list))

    def test_workspace_cleanup_error_preserves_original_build_failure(self):
        self.cache.mkdir()
        with patch.object(build.tempfile.TemporaryDirectory, "cleanup", side_effect=OSError("synthetic cleanup error")), \
             patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, "original compiler error"):
                with build.temporary_build_workspace(self.cache):
                    raise RuntimeError("original compiler error")

    def test_all_explicit_cache_paths_are_under_temp_and_process_local(self):
        before = dict(os.environ)
        with patch.dict(os.environ, {"UV_CACHE_DIR": "global-cache", "PYINSTALLER_CONFIG_DIR": "global-pyi",
                                    "KAGGLEHUB_CACHE": "global-kaggle", "VIRTUAL_ENV": "global-env",
                                    "PYTHONPATH": "global-path"}):
            env = build.build_environment(self.cache, self.work)
            self.assertEqual(os.environ["UV_CACHE_DIR"], "global-cache")
            self.assertNotIn("VIRTUAL_ENV", env)
            self.assertNotIn("PYTHONPATH", env)
            for key in ("UV_CACHE_DIR", "PYINSTALLER_CONFIG_DIR", "KAGGLEHUB_CACHE", "KERAS_HOME",
                        "NUMBA_CACHE_DIR", "LIBROSA_CACHE_DIR", "TFHUB_CACHE_DIR", "XDG_CACHE_HOME",
                        "MPLCONFIGDIR", "PIP_CACHE_DIR", "JOBLIB_TEMP_FOLDER", "TEMP", "TMP", "TMPDIR"):
                self.assertTrue(Path(env[key]).is_relative_to(self.root), key)
                self.assertTrue(Path(env[key]).is_dir(), key)
        self.assertEqual(dict(os.environ), before)

    def test_uv_command_is_isolated_and_selects_exact_interpreter(self):
        cmd = build.uv_command("uv.exe", sys.executable, ROOT / "requirements.txt", ["pytest>=8.0"],
                               ["python", "-B", "-m", "pytest"], self.cache)
        self.assertEqual(cmd[:2], ["uv.exe", "run"])
        for flag in ("--no-project", "--isolated", "--no-config", "--no-python-downloads"):
            self.assertIn(flag, cmd)
        self.assertNotIn("--no-build", cmd)
        self.assertEqual(cmd[cmd.index("--cache-dir") + 1], str(self.cache))
        self.assertEqual(cmd[cmd.index("--python") + 1], sys.executable)
        self.assertEqual(cmd[cmd.index("--with-requirements") + 1], str(ROOT / "requirements.txt"))
        separator = cmd.index("--")
        extras = [cmd[i + 1] for i in range(separator) if cmd[i] == "--with"]
        self.assertEqual(extras, ["pytest>=8.0"])
        self.assertEqual(cmd[separator + 1:], ["python", "-B", "-m", "pytest"])

    def test_uv_resolves_original_requirements_without_platform_specific_pins(self):
        for supported in (False, True):
            with self.subTest(windows=supported), patch.object(build, "uv_bootstrap_supported", return_value=supported):
                for requirements, packages in (
                    (ROOT / "requirements.txt", build.BUILD_PACKAGES + build.TEST_PACKAGES),
                    (ROOT / "requirements.txt", []),
                    (None, build.CONVERSION_PACKAGES),
                ):
                    cmd = build.uv_command("uv", sys.executable, requirements, packages, ["python"], self.cache)
                    separator = cmd.index("--")
                    self.assertEqual([cmd[i + 1] for i in range(separator) if cmd[i] == "--with"], packages)
                    self.assertNotIn("--no-build", cmd)
                    self.assertNotIn("--constraint", cmd)
                    self.assertNotIn("--override", cmd)
                    if requirements is None:
                        self.assertNotIn("--with-requirements", cmd)
                    else:
                        self.assertEqual(cmd[cmd.index("--with-requirements") + 1], str(requirements))

    def test_explicit_previous_model_overrides_source_and_temp_cache(self):
        stage = self.root / "stage"
        source = self.write_model(stage / build.ONNX_MODEL_PATH)
        original = self.write_model(self.root / "installed/yamnet.onnx")
        original.write_bytes(b"old released graph")
        with patch.object(build, "default_model_id", return_value="test"), patch.object(build, "run") as run:
            self.assertEqual(build.prepare_onnx_model(stage, self.cache, "uv", {}, model_from=original), source)
        self.assertEqual(source.read_bytes(), original.read_bytes())
        self.assertEqual(source.with_name(build.MODEL_METADATA).read_bytes(), original.with_name(build.MODEL_METADATA).read_bytes())
        run.assert_not_called()

    def test_invalid_explicit_model_never_triggers_reconversion(self):
        stage = self.root / "stage"
        original = self.write_model(self.root / "installed/yamnet.onnx", cosine=0.1)
        with patch.object(build, "default_model_id", return_value="test"), patch.object(build, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "No replacement model"):
                build.prepare_onnx_model(stage, self.cache, "uv", {}, model_from=original)
        run.assert_not_called()

    def test_previous_distribution_model_has_priority_over_source(self):
        stage = self.root / "stage"
        source = self.write_model(stage / build.ONNX_MODEL_PATH)
        original = self.write_model(self.root / "dist/_internal/assets/yamnet.onnx")
        original.write_bytes(b"last shipped model")
        with patch.object(build, "default_model_id", return_value="test"), patch.object(build, "run") as run:
            self.assertEqual(build.prepare_onnx_model(stage, self.cache, "uv", {}, previous_model=original), source)
        self.assertEqual(source.read_bytes(), original.read_bytes())
        run.assert_not_called()

    def test_packaged_model_must_match_source_bytes_and_metadata(self):
        source = self.write_model(self.root / "source/yamnet.onnx")
        packaged = self.root / "bundle/yamnet.onnx"
        build.copy_model(source, packaged)
        build.verify_packaged_model(source, packaged)
        packaged.write_bytes(b"different graph")
        with self.assertRaisesRegex(RuntimeError, "differs"):
            build.verify_packaged_model(source, packaged)
        build.copy_model(source, packaged)
        packaged.with_name(build.MODEL_METADATA).write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "differs"):
            build.verify_packaged_model(source, packaged)

    def fake_native(self, relative, contents=b"binary"):
        path = self.root / "bundle" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        return path

    def test_qt_pruning_handles_both_layouts_and_transitive_imports(self):
        exe = self.fake_native("AudioSimilarityGrouper.exe")
        core = self.fake_native("_internal/Qt6Core.dll")
        pdf = self.fake_native("_internal/Qt6Pdf.dll")
        quick = self.fake_native("_internal/PySide6/Qt6Quick.dll")
        qml = self.fake_native("_internal/Qt6Qml.dll")
        keyboard = self.fake_native("_internal/PySide6/plugins/platforminputcontexts/qtvirtualkeyboardplugin.dll")
        translation = self.fake_native("_internal/PySide6/translations/qt_es.qm")
        # If retained PE imports QML, also keep its transitive dependency.
        graph = {exe: {"qt6core.dll"}, core: {"qt6qml.dll"}, qml: {"qt6quick.dll"},
                 quick: set(), keyboard: {"qt6pdf.dll"}, pdf: set()}
        with patch.object(build, "native_imports", side_effect=graph.__getitem__):
            build.prune_windows_native_files(exe.parent)
        for path in (exe, core, qml, quick):
            self.assertTrue(path.is_file())
        for path in (pdf, keyboard, translation):
            self.assertFalse(path.exists())

    def test_blas_deduplication_preserves_wheel_copies_and_external_dependencies(self):
        exe = self.fake_native("AudioSimilarityGrouper.exe")
        root_numpy = self.fake_native("_internal/libscipy_openblas64_-a.dll", b"numpy BLAS")
        local_numpy = self.fake_native("_internal/numpy.libs/libscipy_openblas64_-a.dll", b"numpy BLAS")
        root_scipy = self.fake_native("_internal/libscipy_openblas-b.dll", b"scipy BLAS")
        local_scipy = self.fake_native("_internal/scipy.libs/libscipy_openblas-b.dll", b"scipy BLAS")
        root_msvc = self.fake_native("_internal/msvcp140-hash.dll", b"root content")
        local_msvc = self.fake_native("_internal/numpy.libs/msvcp140-hash.dll", b"other bytes!")
        outside = self.fake_native("_internal/another/consumer.pyd")
        numpy_ext = self.fake_native("_internal/numpy/_core/array.pyd")
        graph = {p: set() for p in (exe, root_numpy, local_numpy, root_scipy, local_scipy,
                                    root_msvc, local_msvc, outside, numpy_ext)}
        graph[numpy_ext] = {root_numpy.name.lower()}
        graph[outside] = {root_scipy.name.lower()}
        with patch.object(build, "native_imports", side_effect=graph.__getitem__):
            build.prune_windows_native_files(exe.parent)
        self.assertFalse(root_numpy.exists())
        for path in (local_numpy, root_scipy, local_scipy, root_msvc, local_msvc):
            self.assertTrue(path.is_file())

    def test_unreferenced_regression_dlls_are_removed_in_new_layout(self):
        exe = self.fake_native("AudioSimilarityGrouper.exe")
        names = ("Qt6Pdf.dll", "Qt6Qml.dll", "Qt6QmlMeta.dll", "Qt6QmlModels.dll",
                 "Qt6QmlWorkerScript.dll", "Qt6Quick.dll", "Qt6VirtualKeyboard.dll")
        extras = [self.fake_native(f"_internal/{name}") for name in names]
        kept = [self.fake_native(f"_internal/{name}") for name in ("Qt6Widgets.dll", "Qt6OpenGL.dll", "Qt6Network.dll")]
        for folder, name in (("numpy.libs", "libscipy_openblas64_-a.dll"), ("scipy.libs", "libscipy_openblas-b.dll"),
                             ("numpy.libs", "msvcp140-hash.dll")):
            extras.append(self.fake_native(f"_internal/{name}", name.encode()))
            kept.append(self.fake_native(f"_internal/{folder}/{name}", name.encode()))
        graph = {path: set() for path in [exe, *extras, *kept]}
        with patch.object(build, "native_imports", side_effect=graph.__getitem__):
            build.prune_windows_native_files(exe.parent)
        self.assertTrue(all(not path.exists() for path in extras))
        self.assertTrue(all(path.is_file() for path in kept))

    def test_compact_msvc_alias_deduplication_preserves_canonical_and_wheel_local(self):
        exe = self.fake_native("AudioSimilarityGrouper.exe")
        canonical = self.fake_native("_internal/msvcp140.dll", b"identical MSVC")
        alias = self.fake_native("_internal/msvcp140-hash.dll", b"identical MSVC")
        local = self.fake_native("_internal/numpy.libs/msvcp140-hash.dll", b"identical MSVC")
        external = self.fake_native("_internal/sklearn/consumer.pyd")
        graph = {p: set() for p in (exe, canonical, alias, local, external)}
        graph[external] = {alias.name}
        with patch.object(build, "native_imports", side_effect=graph.__getitem__):
            build.prune_windows_native_files(exe.parent, compact=True)
        self.assertFalse(alias.exists())
        self.assertTrue(canonical.exists())
        self.assertTrue(local.exists())
        manifest = alias.parent / build.NATIVE_ALIAS_MANIFEST
        self.assertEqual(json.loads(manifest.read_text()), ["numpy.libs/msvcp140-hash.dll"])

    def test_msvc_alias_kept_when_an_early_dependency_imports_it(self):
        exe = self.fake_native("AudioSimilarityGrouper.exe")
        canonical = self.fake_native("_internal/msvcp140.dll", b"identical MSVC")
        alias = self.fake_native("_internal/msvcp140-hash.dll", b"identical MSVC")
        local = self.fake_native("_internal/numpy.libs/msvcp140-hash.dll", b"identical MSVC")
        early = self.fake_native("_internal/helper.dll")
        nested = self.fake_native("_internal/helper/sub.dll")
        graph = {p: set() for p in (exe, canonical, alias, local, early, nested)}
        graph[early] = {nested.name}
        graph[nested] = {alias.name}
        with patch.object(build, "native_imports", side_effect=graph.__getitem__):
            build.prune_windows_native_files(exe.parent, compact=True)
        self.assertTrue(alias.exists())
        self.assertTrue(canonical.exists())
        self.assertTrue(local.exists())
        self.assertFalse((alias.parent / build.NATIVE_ALIAS_MANIFEST).exists())

    def test_msvc_alias_kept_when_canonical_content_differs(self):
        exe = self.fake_native("AudioSimilarityGrouper.exe")
        canonical = self.fake_native("_internal/msvcp140.dll", b"different")
        alias = self.fake_native("_internal/msvcp140-hash.dll", b"identical MSVC")
        local = self.fake_native("_internal/numpy.libs/msvcp140-hash.dll", b"identical MSVC")
        consumer = self.fake_native("_internal/sklearn/consumer.pyd")
        graph = {p: set() for p in (exe, canonical, alias, local, consumer)}
        graph[consumer] = {alias.name}
        with patch.object(build, "native_imports", side_effect=graph.__getitem__):
            build.prune_windows_native_files(exe.parent, compact=True)
        self.assertTrue(alias.exists())

    def test_scientific_native_pruning_is_scoped_to_validated_modules(self):
        exe = self.fake_native("AudioSimilarityGrouper.exe")
        highs = self.fake_native("_internal/scipy/optimize/_highspy/_core.cp311-win_amd64.pyd")
        hdbscan = self.fake_native("_internal/sklearn/cluster/_hdbscan/_tree.cp311-win_amd64.pyd")
        required = self.fake_native("_internal/scipy/optimize/_highspy/_highs_options.cp311-win_amd64.pyd")
        blas = self.fake_native("_internal/scipy.libs/libscipy_openblas.dll")
        kmeans = self.fake_native("_internal/sklearn/cluster/_k_means_lloyd.cp311-win_amd64.pyd")
        unrelated = self.fake_native("_internal/scipy/optimize/_highspy_other/_core.cp311-win_amd64.pyd")
        graph = {p: set() for p in (exe, highs, hdbscan, required, blas, kmeans, unrelated)}
        graph[kmeans] = {required.name}
        with patch.object(build, "native_imports", side_effect=graph.__getitem__):
            build.prune_windows_native_files(exe.parent, scientific_excludes=("scipy.optimize._highspy", "sklearn.cluster._hdbscan"), compact=True)
        self.assertFalse(highs.exists())
        self.assertFalse(hdbscan.exists())
        for path in (required, blas, kmeans, unrelated):
            self.assertTrue(path.exists())

    def test_compact_qt_pruning_keeps_icon_and_platform_plugins(self):
        exe = self.fake_native("AudioSimilarityGrouper.exe")
        removed = [self.fake_native(f"_internal/PySide6/plugins/imageformats/{name}")
                   for name in ("qicns.dll", "qtga.dll", "qwbmp.dll")]
        kept = [self.fake_native(f"_internal/PySide6/plugins/{name}") for name in
                ("imageformats/qico.dll", "imageformats/qsvg.dll", "platforms/qwindows.dll", "platforms/qoffscreen.dll")]
        graph = {p: set() for p in (exe, *removed, *kept)}
        with patch.object(build, "native_imports", side_effect=graph.__getitem__):
            build.prune_windows_native_files(exe.parent, compact=True)
        self.assertTrue(all(not p.exists() for p in removed))
        self.assertTrue(all(p.exists() for p in kept))

    def test_build_tool_metadata_cleanup_preserves_runtime_sboms_and_licenses(self):
        bundle = self.root / "bundle"
        metadata = bundle / "_internal/pyside6_essentials-6.12.1.dist-info"
        sboms = metadata / "sboms"
        sboms.mkdir(parents=True)
        removed = [sboms / f"pyside6-tools-essentials-6.12.1.{suffix}" for suffix in ("cdx.json", "spdx", "spdx.json")]
        kept = [sboms / "pyside6-essentials-6.12.1.spdx.json", metadata / "METADATA", metadata / "LICENSE"]
        for path in removed + kept:
            path.write_text("test", encoding="utf-8")
        build.prune_build_metadata(bundle)
        self.assertTrue(all(not p.exists() for p in removed))
        self.assertTrue(all(p.exists() for p in kept))

    def test_runtime_sboms_are_archived_losslessly_without_touching_metadata(self):
        bundle = self.root / "bundle"
        metadata = bundle / "_internal/pyside6_essentials-6.12.1.dist-info"
        sboms = metadata / "sboms"
        sboms.mkdir(parents=True)
        documents = {
            f"pyside6-essentials-6.12.1.{suffix}": (suffix + "\n" + "component and dependency data\n" * 1000).encode()
            for suffix in ("cdx.json", "spdx", "spdx.json")
        }
        for name, data in documents.items():
            (sboms / name).write_bytes(data)
        keep = (metadata / "METADATA", metadata / "RECORD", metadata / "LICENSE",
                sboms / "unrecognized.json", sboms / "NOTICE")
        for path in keep:
            path.write_bytes(b"unchanged")
        build.prune_build_metadata(bundle)
        archive = sboms / "pyside6-runtime-sboms.zip"
        self.assertLess(archive.stat().st_size, sum(map(len, documents.values())))
        with zipfile.ZipFile(archive) as compressed:
            self.assertEqual(set(compressed.namelist()), set(documents))
            self.assertEqual({name: compressed.read(name) for name in documents}, documents)
        self.assertTrue(all(not (sboms / name).exists() for name in documents))
        self.assertTrue(all(path.read_bytes() == b"unchanged" for path in keep))
        before = archive.read_bytes()
        build.prune_build_metadata(bundle)
        self.assertEqual(archive.read_bytes(), before)

    def test_runtime_sbom_compression_failure_preserves_original_documents(self):
        metadata = self.root / "pyside6_essentials-6.12.1.dist-info"
        sboms = metadata / "sboms"
        sboms.mkdir(parents=True)
        document = sboms / "pyside6-essentials-6.12.1.spdx.json"
        data = b"component data\n" * 1000
        document.write_bytes(data)
        with patch.object(build.zipfile.ZipFile, "read", return_value=b"invalid"):
            build.archive_runtime_sboms(metadata)
        self.assertEqual(document.read_bytes(), data)
        self.assertEqual(list(sboms.iterdir()), [document])

    def test_runtime_sbom_compression_skips_when_no_space_is_saved(self):
        metadata = self.root / "pyside6_essentials-6.12.1.dist-info"
        sboms = metadata / "sboms"
        sboms.mkdir(parents=True)
        document = sboms / "pyside6-essentials-6.12.1.spdx.json"
        document.write_bytes(b"small")
        build.archive_runtime_sboms(metadata)
        self.assertEqual(list(sboms.iterdir()), [document])
        self.assertEqual(document.read_bytes(), b"small")

    def test_scientific_overlay_is_child_process_local(self):
        env = {"PYTHONPATH": "existing", "PATH": "original"}
        self.assertEqual(build.scientific_environment(self.root, env)["PYTHONPATH"],
                         str(self.root) + os.pathsep + "existing")
        self.assertEqual(env["PYTHONPATH"], "existing")
        self.assertIs(build.scientific_environment(None, env), env)

    def test_scientific_specialization_falls_back_if_numerical_results_change(self):
        from tools import specialize_scientific as specialization
        origin = self.root / "build-scientific/scipy/__init__.py"
        baseline = {"result": {"digest": "original"}, "loaded": ["scipy.optimize._highspy"], "origins": {}}
        altered = {"result": {"digest": "changed"}, "loaded": [], "origins": {"scipy": str(origin)}}
        events = []

        def run_probe(command, *, env):
            output = Path(command[3])
            events.append(output.stem)
            if output.stem == "specialized":
                self.assertIn(str(origin.parent.parent), env["PYTHONPATH"])
                data = altered
            else:
                self.assertNotIn(str(origin.parent.parent), env.get("PYTHONPATH", ""))
                data = baseline
            output.write_text(json.dumps(data), encoding="utf-8")

        with patch.object(build, "ROOT", self.root), \
             patch.object(specialization, "create_overlay", return_value=["scipy"]), \
             patch.object(build, "checked_run", side_effect=run_probe):
            excludes, result, overlay = build.scientific_exclusions()
        self.assertEqual(events, ["baseline", "specialized", "blocked"])
        self.assertEqual(result, baseline["result"])
        self.assertIsNone(overlay)
        self.assertNotIn("scipy.optimize._highspy", excludes)

    def test_native_scan_failure_skips_optional_pruning_without_failing_build(self):
        exe = self.fake_native("AudioSimilarityGrouper.exe")
        optional = self.fake_native("_internal/Qt6Pdf.dll")
        with patch.object(build, "native_imports", side_effect=ValueError("invalid PE")), \
             patch("builtins.print") as output:
            build.prune_windows_native_files(exe.parent)
        self.assertTrue(optional.is_file())
        self.assertIn("Native DLL pruning skipped", str(output.call_args_list))

    def test_missing_native_directory_skips_optional_pruning(self):
        exe = self.fake_native("AudioSimilarityGrouper.exe")
        with patch("builtins.print") as output:
            build.prune_windows_native_files(exe.parent)
        self.assertIn("Native DLL pruning skipped", str(output.call_args_list))

    def test_frozen_windows_self_test_challenges_openblas_startup_limit(self):
        from types import SimpleNamespace

        exe = self.fake_native("AudioSimilarityGrouper.exe")
        def self_test_run(command, **kwargs):
            env = kwargs["env"]
            self.assertEqual(env["OPENBLAS_NUM_THREADS"], "8")
            self.assertEqual(env["OPENBLAS_DEFAULT_NUM_THREADS"], "8")
            self.assertEqual(env["OMP_NUM_THREADS"], "1")
            Path(command[-1]).write_text(json.dumps({"checks": [{
                "name": "Clustering (K-Means, Mini-Batch, Silhouette)", "ok": True,
                "detail": {"result_sha256": "reference"}}], "ok": True}), encoding="utf-8")
            return 0

        # Replace only build.py's os binding, not the global os.name (which
        # would break pathlib on non-Windows test hosts).
        fake_os = SimpleNamespace(name="nt", environ=dict(os.environ))
        with patch.object(build, "os", fake_os), \
             patch.object(build, "run", side_effect=self_test_run), \
             patch.object(build, "RUN_SELF_TEST_AFTER_BUILD", True), \
             patch.object(build, "BUILD_ONEFILE", False), \
             patch.object(build, "folder_stats", return_value=(0, 0, 0)), \
             patch("builtins.print"):
            build.self_test(exe, bundle_tf=False, clustering_reference={"result_sha256": "reference"})

    def test_successful_compile_stage_accepts_large_distribution(self):
        exe = self.fake_native("AudioSimilarityGrouper.exe")
        model = Path("yamnet.onnx")

        def self_test_run(command, **kwargs):
            Path(command[-1]).write_text(json.dumps({"checks": [], "ok": True,
                                                    "tensorflow_bundled": False}), encoding="utf-8")
            return 0

        with patch.dict(os.environ, {"ASG_BUILD_STAGE": str(build.ROOT)}), \
             patch.object(sys, "prefix", "isolated-env"), \
             patch.object(build, "default_model_id", return_value="test"), \
             patch.object(build, "existing_onnx_model", return_value=(model, {})), \
             patch.object(build, "ensure_icon"), patch.object(build, "print_dependency_versions"), \
             patch.object(build, "run_tests"), patch.object(build, "build", return_value=exe), \
             patch.object(build, "BUILD_ONEFILE", False), patch.object(build, "RUN_SELF_TEST_AFTER_BUILD", True), \
             patch.object(build, "run", side_effect=self_test_run), \
             patch.object(build, "folder_stats", return_value=(350 * 1024**2, 710, 155)), \
             patch("builtins.print") as output:
            build.compile_stage()
        self.assertIn("Output size: 350.0 MiB", str(output.call_args_list))

    def test_verified_runtime_is_cached_before_later_application_failure(self):
        from tools import build_reduced_onnxruntime as reduced
        phases = []
        with patch.dict(os.environ, {"ASG_BUILD_STAGE": str(build.ROOT),
                                    "ASG_REDUCED_RUNTIME_CACHE": str(self.cache)}), \
             patch.object(sys, "prefix", "isolated-env"), \
             patch.object(build, "default_model_id", return_value="test"), \
             patch.object(build, "existing_onnx_model", return_value=(Path("yamnet.onnx"), {})), \
             patch.object(build, "ensure_icon"), patch.object(build, "print_dependency_versions"), \
             patch.object(build, "BUILD_ONEFILE", False), \
             patch.object(reduced, "load_manifest", return_value={}), \
             patch.object(reduced, "verify_installed", side_effect=lambda *a: phases.append("verified")) as verify, \
             patch.object(reduced, "publish_cache", side_effect=lambda *a: phases.append("cached")) as cache, \
             patch.object(build, "run_tests", side_effect=RuntimeError("application test failure")):
            with self.assertRaisesRegex(RuntimeError, "application test failure"):
                build.compile_stage(reduced_onnxruntime=True)
            self.assertEqual(phases, ["verified", "cached"])
            cache.assert_called_once_with(build.ROOT, self.cache)
            cache.reset_mock()
            verify.side_effect = RuntimeError("embedding validation failed")
            with self.assertRaisesRegex(RuntimeError, "embedding validation failed"):
                build.compile_stage(reduced_onnxruntime=True)
            cache.assert_not_called()

    def test_existing_uv_on_path_is_not_modified(self):
        with patch.object(build.shutil, "which", return_value="C:/Tools/uv.exe"), \
             patch.object(build.urllib.request, "urlopen") as download:
            self.assertEqual(build.ensure_uv(self.cache), "C:/Tools/uv.exe")
        download.assert_not_called()
        self.assertFalse(self.cache.exists())

    def test_missing_uv_is_hash_verified_and_reused(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("uv-x86_64-pc-windows-msvc/uv.exe", b"verified uv")
            archive.writestr("../not-extracted", b"ignored")
        data = stream.getvalue()
        with patch.object(build.shutil, "which", return_value=None), \
             patch.object(build, "uv_bootstrap_supported", return_value=True), \
             patch.object(build, "UV_ARCHIVE_SHA256", hashlib.sha256(data).hexdigest()), \
             patch.object(build.urllib.request, "urlopen", return_value=io.BytesIO(data)) as download:
            result = Path(build.ensure_uv(self.cache))
            self.assertEqual(result.read_bytes(), b"verified uv")
            self.assertEqual(list(result.parent.iterdir()), [result])
            self.assertEqual(build.ensure_uv(self.cache), str(result))
            download.assert_called_once()
        self.assertFalse((result.parent.parent / "not-extracted").exists())

    def test_bad_uv_checksum_never_installs_executable(self):
        with patch.object(build.shutil, "which", return_value=None), \
             patch.object(build, "uv_bootstrap_supported", return_value=True), \
             patch.object(build.urllib.request, "urlopen", return_value=io.BytesIO(b"invalid")):
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                build.ensure_uv(self.cache)
        self.assertEqual(list(build.uv_cache_directory(self.cache).iterdir()), [])

    def test_verified_model_requires_matching_metadata(self):
        model = self.write_model(self.root / "yamnet.onnx")
        self.assertEqual(build.existing_onnx_model(model, "test")[0], model)
        self.assertIsNone(build.existing_onnx_model(model, "other")[0])
        self.write_model(model, cosine=0.9)
        self.assertIsNone(build.existing_onnx_model(model, "test")[0])
        self.write_model(model, diff=0.1)
        self.assertIsNone(build.existing_onnx_model(model, "test")[0])

    def test_model_cache_key_includes_converter_and_model_id(self):
        converter = self.root / "converter.py"
        converter.write_text("first", encoding="utf-8")
        first = build.model_cache_path(self.cache, converter, "test")
        self.assertNotEqual(first, build.model_cache_path(self.cache, converter, "other"))
        converter.write_text("second", encoding="utf-8")
        self.assertNotEqual(first, build.model_cache_path(self.cache, converter, "test"))

    def test_cached_model_is_published_as_a_verified_pair(self):
        source = self.write_model(self.root / "source/yamnet.onnx")
        target = self.cache / "models/key/yamnet.onnx"
        build.cache_model(source, target, "test")
        self.assertEqual(build.existing_onnx_model(target, "test")[0], target)
        self.assertEqual(target.read_bytes(), source.read_bytes())
        self.assertEqual(list(target.parent.parent.iterdir()), [target.parent])

    def test_existing_source_model_skips_conversion(self):
        stage = self.root / "project"
        model = self.write_model(stage / build.ONNX_MODEL_PATH)
        with patch.object(build, "default_model_id", return_value="test"), patch.object(build, "run") as run:
            self.assertEqual(build.prepare_onnx_model(stage, self.cache, "uv", {}), model)
        run.assert_not_called()

    def test_cached_model_skips_conversion(self):
        stage = self.root / "project"
        converter = stage / "tools/convert_yamnet_to_onnx.py"
        converter.parent.mkdir(parents=True)
        converter.write_text("converter", encoding="utf-8")
        cached = self.write_model(build.model_cache_path(self.cache, converter, "test"))
        with patch.object(build, "default_model_id", return_value="test"), patch.object(build, "run") as run:
            model = build.prepare_onnx_model(stage, self.cache, "uv", {})
        run.assert_not_called()
        self.assertEqual(model, stage / build.ONNX_MODEL_PATH)
        self.assertEqual(model.read_bytes(), cached.read_bytes())

    def test_model_conversion_has_separate_environment_without_runtime_requirements(self):
        stage = self.root / "project"
        converter = stage / "tools/convert_yamnet_to_onnx.py"
        converter.parent.mkdir(parents=True)
        converter.write_text("converter", encoding="utf-8")
        target = stage / build.ONNX_MODEL_PATH

        def convert(command, **kwargs):
            self.assertNotIn("--with-requirements", command)
            self.assertIn("tensorflow>=2.15", command)
            self.assertNotIn("pyinstaller>=6.5", command)
            self.write_model(target)
            return 0

        with patch.object(build, "default_model_id", return_value="test"), patch.object(build, "run", side_effect=convert):
            self.assertEqual(build.prepare_onnx_model(stage, self.cache, "uv", {}), target)
        cached = build.model_cache_path(self.cache, converter, "test")
        self.assertTrue(cached.is_file())

    def test_original_default_tensorflow_fallback_and_explicit_modes(self):
        self.assertEqual(build.BUNDLE_TENSORFLOW, "auto")
        model = Path("yamnet.onnx")
        self.assertTrue(build.should_bundle_tensorflow(None, "auto"))
        self.assertFalse(build.should_bundle_tensorflow(model, "auto"))
        with self.assertRaisesRegex(RuntimeError, "no verified ONNX"):
            build.should_bundle_tensorflow(None, False)
        self.assertFalse(build.should_bundle_tensorflow(model, False))
        self.assertTrue(build.should_bundle_tensorflow(None, True))
        self.assertTrue(build.should_bundle_tensorflow(model, True))

    def test_stage_project_does_not_copy_local_build_artifacts(self):
        repo, stage = self.root / "repo", self.root / "stage"
        for folder in ("src", "tests", "tools", "assets", "dist", ".venv", "build"):
            (repo / folder).mkdir(parents=True)
        for filename in ("build.py", "requirements.txt", "requirements-dev.txt", "pytest.ini", "old.spec"):
            (repo / filename).write_text("test", encoding="utf-8")
        (repo / "src" / "cache.pyc").write_bytes(b"cache")
        (repo / "assets" / "yamnet.onnx.partial").write_bytes(b"partial")
        build.stage_project(repo, stage)
        self.assertEqual({p.name for p in stage.iterdir()}, {"src", "tests", "tools", "assets", "build.py",
                         "requirements.txt", "requirements-dev.txt", "pytest.ini"})
        self.assertFalse((stage / "src/cache.pyc").exists())
        self.assertFalse((stage / "assets/yamnet.onnx.partial").exists())

    def test_publication_replaces_only_previous_product(self):
        stage, repo = self.root / "stage", self.root / "repo"
        with patch.object(build, "BUILD_ONEFILE", False):
            new, old = build.built_executable(stage), build.built_executable(repo)
            for exe, contents in ((new, b"new"), (old, b"old")):
                exe.parent.mkdir(parents=True)
                exe.write_bytes(contents)
            other = repo / "dist/other.txt"
            other.write_bytes(b"other")
            self.assertEqual(build.publish_distribution(stage, repo), old)
            self.assertEqual(old.read_bytes(), b"new")
            self.assertEqual(other.read_bytes(), b"other")
            self.assertEqual({p.name for p in other.parent.iterdir()}, {build.APP_EXE_NAME, "other.txt"})

    def test_failed_copy_preserves_previous_product(self):
        stage, repo = self.root / "stage", self.root / "repo"
        with patch.object(build, "BUILD_ONEFILE", False):
            old = build.built_executable(repo)
            old.parent.mkdir(parents=True)
            old.write_bytes(b"old")
            with patch.object(build.shutil, "copytree", side_effect=OSError("copy failed")):
                with self.assertRaises(OSError):
                    build.publish_distribution(stage, repo)
            self.assertEqual(old.read_bytes(), b"old")

    def test_onefile_publication_preserves_unrelated_dist_files(self):
        stage, repo = self.root / "stage", self.root / "repo"
        with patch.object(build, "BUILD_ONEFILE", True):
            source, dest = build.built_executable(stage), build.built_executable(repo)
            source.parent.mkdir(parents=True)
            source.write_bytes(b"single exe")
            self.assertEqual(build.publish_distribution(stage, repo), dest)
            self.assertEqual(dest.read_bytes(), b"single exe")


    def fake_checkout(self):
        repo = self.root / "checkout"
        for folder in ("src/audio_similarity_grouper", "tests", "tools", "assets"):
            (repo / folder).mkdir(parents=True)
        for filename in ("build.py", "requirements.txt", "requirements-dev.txt", "pytest.ini"):
            (repo / filename).write_text("test", encoding="utf-8")
        (repo / "src/audio_similarity_grouper/settings.py").write_text(
            'DEFAULT_YAMNET_MODEL_ID = "test"\n', encoding="utf-8")
        (repo / "tools/convert_yamnet_to_onnx.py").write_text("converter", encoding="utf-8")
        return repo

    def test_build_orchestrator_publishes_only_validated_output_and_removes_workspace(self):
        repo = self.fake_checkout()
        original = self.write_model(repo / build.ONNX_MODEL_PATH)
        workspaces = []

        def compile(command, *, cwd, env):
            workspaces.append(cwd.parent)
            self.assertTrue(cwd.is_relative_to(self.cache))
            self.assertEqual(env["ASG_BUILD_STAGE"], str(cwd.resolve()))
            self.assertTrue((cwd / build.ONNX_MODEL_PATH).is_file())
            self.assertNotIn("tensorflow>=2.15", command)
            self.assertIn("--_compile", command)
            self.assertNotIn("--reduced-onnxruntime", command)
            self.assertNotIn("--lean-scientific", command)
            exe = build.built_executable(cwd)
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"new distribution")

        with patch.object(build, "ROOT", repo), patch.object(build, "temporary_build_cache_directory", return_value=self.cache), \
             patch.object(build, "ensure_uv", return_value="uv"), patch.object(build, "checked_run", side_effect=compile), \
             patch.object(build, "uv_bootstrap_supported", return_value=True), \
             patch.object(sys, "argv", ["build.py", "--no-compact"]):
            self.assertEqual(build.main(), 0)
        self.assertEqual(build.built_executable(repo).read_bytes(), b"new distribution")
        self.assertEqual(original.read_bytes(), b"mock verified ONNX")
        self.assertFalse(workspaces[0].exists())
        for name in ("build", ".venv", "AudioSimilarityGrouper.spec", ".pytest_cache"):
            self.assertFalse((repo / name).exists())

    def test_compact_build_selects_verified_wheel_and_publishes_only_after_validation(self):
        from tools import build_reduced_onnxruntime as reduced
        repo = self.fake_checkout()
        original = self.write_model(repo / build.ONNX_MODEL_PATH)
        phases = []
        wheel = "onnxruntime-1.32.0-cp311-cp311-win_amd64.whl"

        def run_phase(command, *, cwd, env):
            if str(cwd / "tools/build_reduced_onnxruntime.py") in command:
                phases.append("official reference and native wheel")
                self.assertIn("--model", command)
                self.assertNotIn("--_compile", command)
                return
            phases.append("candidate compilation")
            self.assertIn("--_compile", command)
            self.assertIn("--lean-scientific", command)
            self.assertIn("--reduced-onnxruntime", command)
            self.assertEqual(env["ASG_REDUCED_RUNTIME_CACHE"], str(self.cache))
            self.assertIn(str(cwd / wheel), command)
            self.assertIn("numpy==2.3.5", command)
            self.assertEqual((cwd / build.ONNX_MODEL_PATH).read_bytes(), original.read_bytes())
            exe = build.built_executable(cwd)
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"new distribution")

        with patch.object(build, "ROOT", repo), patch.object(build, "temporary_build_cache_directory", return_value=self.cache), \
             patch.object(build, "ensure_uv", return_value="uv"), patch.object(build, "uv_bootstrap_supported", return_value=True), \
             patch.object(build, "checked_run", side_effect=run_phase), \
             patch.object(reduced, "load_manifest", return_value={"wheel": wheel, "numpy_version": "2.3.5"}), \
             patch.object(reduced, "publish_cache", side_effect=lambda *a: phases.append("validated wheel cache")), \
             patch.object(sys, "argv", ["build.py"]):
            self.assertEqual(build.main(), 0)
        # Cache publication is handled inside the isolated process, immediately
        # after numerical validation; this mock replaces that whole process.
        self.assertEqual(phases, ["official reference and native wheel", "candidate compilation"])
        self.assertEqual(build.built_executable(repo).read_bytes(), b"new distribution")

    def test_compact_failure_does_not_publish_candidate_or_cache(self):
        from tools import build_reduced_onnxruntime as reduced
        repo = self.fake_checkout()
        self.write_model(repo / build.ONNX_MODEL_PATH)
        exe = build.built_executable(repo)
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"previous distribution")
        with patch.object(build, "ROOT", repo), patch.object(build, "temporary_build_cache_directory", return_value=self.cache), \
             patch.object(build, "ensure_uv", return_value="uv"), patch.object(build, "uv_bootstrap_supported", return_value=True), \
             patch.object(build, "checked_run", side_effect=[None, RuntimeError("embedding validation failed")]), \
             patch.object(reduced, "load_manifest", return_value={"wheel": "candidate.whl", "numpy_version": "2.3.5"}), \
             patch.object(reduced, "publish_cache") as cache, patch.object(sys, "argv", ["build.py", "--compact"]):
            with self.assertRaisesRegex(RuntimeError, "embedding validation failed"):
                build.main()
        cache.assert_not_called()
        self.assertEqual(exe.read_bytes(), b"previous distribution")

    def test_auto_fallback_installs_tensorflow_if_conversion_fails(self):
        repo = self.fake_checkout()

        def compile(command, *, cwd, env):
            self.assertIn("tensorflow>=2.15", command)
            self.assertIn("kagglehub>=0.2", command)
            self.assertIn("--_compile", command)
            exe = build.built_executable(cwd)
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"mock TensorFlow distribution")

        with patch.object(build, "ROOT", repo), patch.object(build, "temporary_build_cache_directory", return_value=self.cache), \
             patch.object(build, "ensure_uv", return_value="uv"), patch.object(build, "prepare_onnx_model", return_value=None), \
             patch.object(build, "checked_run", side_effect=compile), patch.object(build, "BUNDLE_TENSORFLOW", "auto"), \
             patch.object(sys, "argv", ["build.py", "--no-compact"]):
            self.assertEqual(build.main(), 0)
        self.assertEqual(build.built_executable(repo).read_bytes(), b"mock TensorFlow distribution")

    def test_failed_build_cleans_workspace_without_touching_previous_distribution(self):
        repo = self.fake_checkout()
        self.write_model(repo / build.ONNX_MODEL_PATH)
        exe = build.built_executable(repo)
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"previous distribution")
        workspaces = []

        def fail(command, *, cwd, env):
            workspaces.append(cwd.parent)
            raise RuntimeError("synthetic compiler failure")

        with patch.object(build, "ROOT", repo), patch.object(build, "temporary_build_cache_directory", return_value=self.cache), \
             patch.object(build, "ensure_uv", return_value="uv"), patch.object(build, "checked_run", side_effect=fail), \
             patch.object(sys, "argv", ["build.py", "--no-compact"]):
            with self.assertRaisesRegex(RuntimeError, "compiler failure"):
                build.main()
        self.assertEqual(exe.read_bytes(), b"previous distribution")
        self.assertFalse(workspaces[0].exists())

    def test_internal_compile_does_not_inherit_public_default(self):
        with patch.object(build, "uv_bootstrap_supported", return_value=True), \
             patch.object(sys, "argv", ["build.py", "--_compile"]), \
             patch.object(build, "compile_stage") as compile_stage:
            self.assertEqual(build.main(), 0)
        compile_stage.assert_called_once_with(lean_scientific=False, reduced_onnxruntime=False)

    def test_explicit_compact_alias_and_incompatible_switches(self):
        with patch.object(build, "uv_bootstrap_supported", return_value=True), \
             patch.object(sys, "argv", ["build.py", "--_compile", "--compact"]), \
             patch.object(build, "compile_stage") as compile_stage:
            self.assertEqual(build.main(), 0)
        compile_stage.assert_called_once_with(lean_scientific=True, reduced_onnxruntime=True)
        for argv in (["--compact", "--no-compact"], ["--no-compact", "--lean-scientific"],
                     ["--test-only", "--compact"]):
            with patch.object(sys, "argv", ["build.py", *argv]), self.assertRaises(SystemExit):
                build.main()

    def test_test_only_without_coverage_runs_in_temporary_copy(self):
        repo = self.fake_checkout()
        workspaces = []

        def test_run(command, *, cwd, env):
            workspaces.append(cwd.parent)
            self.assertTrue(cwd.is_relative_to(self.cache))
            self.assertIn("pytest>=8.0", command)
            self.assertNotIn("pyinstaller>=6.5", command)
            self.assertNotIn("tensorflow>=2.15", command)
            self.assertNotIn("--cov=src", command)
            self.assertEqual(env["QT_QPA_PLATFORM"], "offscreen")

        with patch.object(build, "ROOT", repo), patch.object(build, "temporary_build_cache_directory", return_value=self.cache), \
             patch.object(build, "ensure_uv", return_value="uv"), patch.object(build, "checked_run", side_effect=test_run), \
             patch.object(sys, "argv", ["build.py", "--test-only"]):
            self.assertEqual(build.main(), 0)
        self.assertFalse(workspaces[0].exists())
        self.assertFalse((repo / "dist").exists())


if __name__ == "__main__":
    unittest.main()
