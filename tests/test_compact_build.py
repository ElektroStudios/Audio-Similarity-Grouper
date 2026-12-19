"""Regression checks for the compact deployment tools; no native compilation or network."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import build_reduced_onnxruntime as ort
from tools import probe_scientific as science


class ReducedRuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def fake_wheel(self, root):
        root.mkdir(parents=True, exist_ok=True)
        path = root / 'onnxruntime-1.32.0-cp311-cp311-win_amd64.whl'
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('onnxruntime/capi/onnxruntime_pybind11_state.pyd', b'reduced extension')
            archive.writestr('onnxruntime/capi/onnxruntime_providers_shared.dll', b'provider')
        return path

    def test_msvc_wrapper_uses_relative_command_and_preserves_environment(self):
        work = self.root / 'build workspace'
        work.mkdir()
        vcvars = self.root / 'Visual Studio 18' / 'VC' / 'vcvars64.bat'
        env = {'COMSPEC': 'cmd.exe', 'PATH': 'original'}
        output = '=C:=C:\\work\r\nPath=C:\\Herramientas\\ñ\r\nINCLUDE=a=b\r\nLIB=lib\r\nVSCMD_ARG_TGT_ARCH=x64\r\nASG_VCVARS64=temporary\r\n'
        with patch.object(ort.subprocess, 'check_output', return_value=output) as capture:
            activated = ort.capture_msvc_environment(vcvars, work, env)
        args, kwargs = capture.call_args
        self.assertEqual(args[0], ['cmd.exe', '/d', '/u', '/v:off', '/c', r'.\msvc-env.cmd'])
        self.assertEqual(kwargs['cwd'], work)
        self.assertEqual(kwargs['encoding'], 'utf-16-le')
        self.assertEqual(kwargs['env']['ASG_VCVARS64'], str(vcvars))
        self.assertNotIn('ASG_VCVARS64', env)
        self.assertNotIn('ASG_VCVARS64', activated)
        self.assertEqual(activated['PATH'], 'C:\\Herramientas\\ñ')
        self.assertEqual(activated['INCLUDE'], 'a=b')
        self.assertNotIn('', activated)
        self.assertEqual((work / 'msvc-env.cmd').read_bytes(),
                         b'@echo off\r\ncall "%ASG_VCVARS64%" >nul\r\n'
                         b'if errorlevel 1 exit /b %errorlevel%\r\nset\r\n')

    @unittest.skipUnless(os.name == 'nt', 'Requires native Windows CMD')
    def test_msvc_wrapper_executes_real_batch_in_path_with_spaces(self):
        work = self.root / 'build workspace'
        work.mkdir()
        tools = self.root / 'Visual Studio 18 Professional'
        tools.mkdir()
        vcvars = tools / 'vcvars64.bat'
        vcvars.write_bytes(b'@echo off\r\nset "ASG_TEST_MARKER=works=a=b"\r\nexit /b 0\r\n')
        activated = ort.capture_msvc_environment(vcvars, work, dict(os.environ))
        self.assertEqual(activated['ASG_TEST_MARKER'], 'works=a=b')
        self.assertNotIn('ASG_VCVARS64', activated)
        vcvars.write_bytes(b'@echo off\r\nexit /b 23\r\n')
        with self.assertRaises(subprocess.CalledProcessError) as failure:
            ort.capture_msvc_environment(vcvars, work, dict(os.environ))
        self.assertEqual(failure.exception.returncode, 23)

    def test_msvc_activation_finds_vswhere_and_checks_activated_toolchain(self):
        install = self.root / 'Visual Studio 18 Professional'
        vcvars = install / 'VC' / 'Auxiliary' / 'Build' / 'vcvars64.bat'
        vcvars.parent.mkdir(parents=True)
        vcvars.touch()
        ready = {'PATH': 'compiler path', 'INCLUDE': 'include', 'LIB': 'lib', 'VSCMD_ARG_TGT_ARCH': 'x64'}
        with patch.dict(os.environ, {'PATH': 'initial'}, clear=True), \
                patch.object(ort.shutil, 'which', side_effect=lambda name, **kwargs: name), \
                patch.object(ort.subprocess, 'check_output', return_value=str(install)) as discover, \
                patch.object(ort, 'capture_msvc_environment', return_value=ready) as capture:
            self.assertEqual(ort.msvc_environment(self.root), ready)
            self.assertIn('-prerelease', discover.call_args.args[0])
            capture.assert_called_once_with(vcvars, self.root, {'PATH': 'initial'})
            capture.return_value = dict(ready, VSCMD_ARG_TGT_ARCH='x86')
            with self.assertRaisesRegex(RuntimeError, 'x64 MSVC'):
                ort.msvc_environment(self.root)

    def test_short_workspace_is_real_and_cleaned_on_failure(self):
        work = None
        (self.root / 'keep').write_text('untouched', encoding='utf-8')
        with patch.object(ort.subprocess, 'run') as command:
            with self.assertRaisesRegex(RuntimeError, 'simulated failure'):
                with ort.short_native_workspace(self.root) as work:
                    self.assertEqual(work.parent, self.root.absolute())
                    self.assertTrue(work.is_dir())
                    self.assertFalse(work.is_symlink())
                    (work / 'marker').write_text('physical', encoding='utf-8')
                    raise RuntimeError('simulated failure')
            command.assert_not_called()
        self.assertFalse(work.exists())
        self.assertEqual((self.root / 'keep').read_text(encoding='utf-8'), 'untouched')

    def test_native_wheel_preserves_wheel_and_uses_real_temporary_paths(self):
        cache = self.root / 'AudioSimilarityGrouper'
        work = cache / 'asg-build-test'
        work.mkdir(parents=True)
        config = work / 'ops.config'
        config.write_text('ai.onnx;17;Add\n', encoding='utf-8')
        native_roots = []
        def fake_run(command, **kwargs):
            if command[0] == 'git':
                native_roots.append(kwargs['cwd'])
                self.assertEqual(kwargs['cwd'].parent, self.root)
                self.assertEqual(Path(kwargs['env']['TEMP']).parent, kwargs['cwd'])
                self.assertEqual((kwargs['cwd'] / 'ops.config').read_bytes(), config.read_bytes())
            else:
                self.assertEqual(command[-1], native_roots[0] / 'ops.config')
                self.fake_wheel(native_roots[0] / 'out' / 'Release')
        with patch.object(ort, 'msvc_environment', return_value={'PATH': 'compiler'}), \
                patch.object(ort.shutil, 'which', return_value='git'), \
                patch.object(ort, 'run', side_effect=fake_run):
            result = ort.native_wheel('1.32.0', config, work, 'uv', 'python', cache / 'uv')
        self.assertEqual(result.parent, work)
        self.assertTrue(result.is_file())
        self.assertFalse(native_roots[0].exists())

    def test_native_options_limit_paths_and_disable_unused_build_artifacts(self):
        options = ort.native_build_options(self.root / 'out', self.root / 'ops.config')
        self.assertIn('CMAKE_OBJECT_PATH_MAX=128', options)
        self.assertIn('onnxruntime_BUILD_UNIT_TESTS=OFF', options)
        self.assertIn('CMAKE_MSVC_DEBUG_INFORMATION_FORMAT=$<$<CONFIG:Debug,RelWithDebInfo>:ProgramDatabase>', options)
        self.assertIn('--skip_pip_install', options)
        self.assertIn('--include_ops_by_config', options)
        self.assertNotIn('--minimal_build', options)

    def test_native_driver_preflights_before_full_build(self):
        events = []
        def run(command, **kwargs):
            events.append(command[-1])
        with patch.object(ort, 'run', side_effect=run), \
                patch.object(ort, 'preflight_native_objects', side_effect=lambda *a: events.append('preflight')):
            ort.native_build_driver(self.root / 'ort', self.root / 'out', self.root / 'ops.config')
        self.assertEqual(events, ['--update', 'preflight', '--build'])
        events.clear()
        with patch.object(ort, 'run', side_effect=run), \
                patch.object(ort, 'preflight_native_objects', side_effect=RuntimeError('path failure')):
            with self.assertRaisesRegex(RuntimeError, 'path failure'):
                ort.native_build_driver(self.root / 'ort', self.root / 'out', self.root / 'ops.config')
        self.assertEqual(events, ['--update'])

    def test_preflight_checks_generated_paths_and_builds_delay_hook(self):
        target = 'CMakeFiles/onnxruntime_pybind11_state.dir/123/delay_load_hook.cc.obj'
        targets = f'{target}: CXX_COMPILER__test\nother.obj: CXX_COMPILER__test\nother.dll: LINKER\n'
        self.assertEqual(ort.ninja_object_targets('Z:/out/x.obj: RULE\nfoo.dll: RULE'), ['Z:/out/x.obj'])
        with patch.object(ort.shutil, 'which', return_value='ninja'), \
                patch.object(ort.subprocess, 'check_output', return_value=targets), \
                patch.object(ort, 'run') as run:
            ort.preflight_native_objects(self.root / 'out')
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][-1], target)
        with patch.object(ort.shutil, 'which', return_value='ninja'), \
                patch.object(ort.subprocess, 'check_output', return_value='a/' * 130 + 'file.obj: RULE'), \
                patch.object(ort, 'run') as run:
            with self.assertRaisesRegex(RuntimeError, 'too long'):
                ort.preflight_native_objects(self.root / 'out')
            run.assert_not_called()

    def test_operator_union_includes_nested_graphs_and_function_opsets(self):
        attr = SimpleNamespace(GRAPH=5, GRAPHS=10)
        def op(domain, version):
            return SimpleNamespace(domain=domain, version=version)
        def node(domain, kind, attributes=()):
            return SimpleNamespace(domain=domain, op_type=kind, attribute=attributes)
        nested = SimpleNamespace(node=[node('', 'Add')])
        branches = SimpleNamespace(type=attr.GRAPHS, graphs=[nested])
        branch = SimpleNamespace(type=attr.GRAPH, g=SimpleNamespace(node=[node('', 'Cast')]))
        model = SimpleNamespace(opset_import=[op('', 17), op('com.microsoft', 1)],
                                graph=SimpleNamespace(node=[node('', 'If', [branch, branches]),
                                                           node('com.microsoft', 'FusedConv')]),
                                functions=[SimpleNamespace(opset_import=[op('', 13)],
                                                           node=[node('', 'Mul')])])
        fake_onnx = SimpleNamespace(AttributeProto=attr, load=lambda *a, **k: model)
        with patch.dict(sys.modules, {'onnx': fake_onnx}):
            self.assertEqual(ort.operator_config([Path('original'), Path('optimized')]),
                             'ai.onnx;13;Mul\nai.onnx;17;Add,Cast,If\ncom.microsoft;1;FusedConv\n')

    def test_cache_key_distinguishes_operators_and_versions(self):
        first = ort.cache_key('ai.onnx;17;Add\n', '1.32.0', '2.3.5')
        self.assertEqual(first, ort.cache_key('ai.onnx;17;Add\n', '1.32.0', '2.3.5'))
        self.assertNotEqual(first, ort.cache_key('ai.onnx;17;Mul\n', '1.32.0', '2.3.5'))
        self.assertNotEqual(first, ort.cache_key('ai.onnx;17;Add\n', '1.32.1', '2.3.5'))
        self.assertNotEqual(first, ort.cache_key('ai.onnx;17;Add\n', '1.32.0', '2.4.0'))

    def test_cache_rejects_modified_wheel_and_unsafe_filename(self):
        wheel = self.fake_wheel(self.root)
        meta = self.root / 'wheel.json'
        info = {'wheel': wheel.name, 'sha256': ort.sha256(wheel)}
        meta.write_text(json.dumps(info))
        self.assertEqual(ort.cached_wheel(self.root, '1.32.0'), wheel)
        self.assertIsNone(ort.cached_wheel(self.root, '1.32.1'))
        wheel.write_bytes(b'changed')
        self.assertIsNone(ort.cached_wheel(self.root, '1.32.0'))
        info['wheel'] = '../' + wheel.name
        meta.write_text(json.dumps(info))
        self.assertIsNone(ort.cached_wheel(self.root, '1.32.0'))

    def test_candidate_binary_identity_is_verified_not_just_package_version(self):
        wheel = self.fake_wheel(self.root)
        native = ort.wheel_native_hashes(wheel)
        self.assertEqual(len(native), 2)
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(self.root / 'installed')
        installed = self.root / 'installed'
        ort.verify_native_files(installed, {'native': native})
        ext = installed / 'onnxruntime/capi/onnxruntime_pybind11_state.pyd'
        ext.write_bytes(b'official instead')
        with self.assertRaisesRegex(RuntimeError, 'missing or different'):
            ort.verify_native_files(installed, {'native': native})

    def test_manifest_and_cache_publication_are_integrity_checked(self):
        stage = self.root / 'stage'
        wheel = self.fake_wheel(stage)
        ref = stage / ort.REFERENCE
        ref.write_bytes(b'reference')
        info = {'wheel': wheel.name, 'wheel_sha256': ort.sha256(wheel),
                'reference_sha256': ort.sha256(ref), 'native': ort.wheel_native_hashes(wheel),
                'cache_key': 'a' * 64}
        (stage / ort.MANIFEST).write_text(json.dumps(info))
        cache = self.root / 'cache'
        ort.publish_cache(stage, cache)
        cached = ort.cached_wheel(cache / 'ort-wheels' / info['cache_key'], '1.32.0')
        self.assertIsNotNone(cached)
        self.assertEqual(ort.sha256(cached), ort.sha256(wheel))
        ref.write_bytes(b'changed')
        with self.assertRaisesRegex(RuntimeError, 'integrity'):
            ort.load_manifest(stage)

    def test_reference_comparison_uses_existing_embedding_tolerance(self):
        import numpy as np
        ref = self.root / ort.REFERENCE
        vector = np.ones(1024, dtype=np.float32)
        np.savez(ref, labels=np.array(['sample']), vectors=vector[None, :])
        with patch.object(ort, 'engine_samples', return_value=iter([('sample', vector.copy())])):
            result = ort.compare_reference(self.root / 'model.onnx', ref)
        self.assertEqual(result['bit_identical'], 1)
        with patch.object(ort, 'engine_samples', return_value=iter([('sample', vector * 2)])):
            with self.assertRaisesRegex(RuntimeError, 'tolerance'):
                ort.compare_reference(self.root / 'model.onnx', ref)


class ScientificPackagingTests(unittest.TestCase):
    def test_only_optional_unobserved_modules_are_excluded(self):
        selected = science.select_candidates(['scipy.io.matlab', 'sklearn.svm._base'])
        self.assertNotIn('scipy.io', selected)
        self.assertNotIn('sklearn.svm', selected)
        self.assertIn('scipy.odr', selected)
        for required in ('scipy.linalg', 'scipy.sparse', 'sklearn.cluster', 'sklearn.metrics',
                         'sklearn.preprocessing', 'threadpoolctl', 'numpy'):
            self.assertNotIn(required, selected)

    def test_finder_blocks_submodules_but_not_unrelated_packages(self):
        finder = science.ExcludeFinder(['scipy.io'])
        with self.assertRaises(ModuleNotFoundError):
            finder.find_spec('scipy.io.matlab')
        self.assertIsNone(finder.find_spec('scipy.linalg'))
        self.assertIsNone(finder.find_spec('scipy.io_other'))

    def test_qt_essentials_keeps_original_version_reporting(self):
        from importlib.metadata import PackageNotFoundError
        from audio_similarity_grouper.platform_utils import package_version
        def version(name):
            if name == 'PySide6-Essentials':
                return '6.10.0'
            raise PackageNotFoundError(name)
        with patch('importlib.metadata.version', side_effect=version):
            self.assertEqual(package_version('PySide6', 'PySide6'), '6.10.0')


if __name__ == '__main__':
    unittest.main()
