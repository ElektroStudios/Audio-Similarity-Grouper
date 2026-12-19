"""Build a CPU-only, operator-reduced ONNX Runtime wheel for the existing YAMNet.

Invoked by build.py in an isolated environment with the official runtime. The
original ONNX is never rewritten. The official and candidate runtimes are tested
in different processes with the application's actual inference engine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'reduced-runtime.json'
REFERENCE = 'runtime-reference.npz'
OFFICIAL_REPO = 'https://github.com/microsoft/onnxruntime.git'


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def run(command, *, cwd=None, env=None):
    command = list(map(str, command))
    print('  > ' + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def operator_entries(model):
    """Include subgraphs and local ONNX functions; keep each imported opset."""
    import onnx
    entries = {}

    def nodes(items, versions):
        for node in items:
            domain = node.domain or 'ai.onnx'
            if domain not in versions:
                raise RuntimeError(f'Missing opset import for {domain}:{node.op_type}')
            entries.setdefault((domain, versions[domain]), set()).add(node.op_type)
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    nodes(attr.g.node, versions)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for graph in attr.graphs:
                        nodes(graph.node, versions)

    versions = {op.domain or 'ai.onnx': op.version for op in model.opset_import}
    nodes(model.graph.node, versions)
    for function in model.functions:
        local_versions = dict(versions)
        local_versions.update({op.domain or 'ai.onnx': op.version for op in function.opset_import})
        nodes(function.node, local_versions)
    return entries


def operator_config(paths):
    import onnx
    merged = {}
    for path in paths:
        for key, ops in operator_entries(onnx.load(str(path), load_external_data=False)).items():
            merged.setdefault(key, set()).update(ops)
    if not merged:
        raise RuntimeError('The operator configuration is empty.')
    return ''.join(f'{domain};{version};{",".join(sorted(ops))}\n'
                   for (domain, version), ops in sorted(merged.items()))


def collect_config(model: Path, work: Path) -> str:
    import onnxruntime as ort
    paths = [model]
    # The application's normal ORT_ENABLE_ALL can introduce fused operators.
    # Include original and intermediate optimized graphs, not just the raw graph.
    for level in ('ORT_ENABLE_BASIC', 'ORT_ENABLE_EXTENDED', 'ORT_ENABLE_ALL'):
        target = work / f'{level}.onnx'
        options = ort.SessionOptions()
        options.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
        options.optimized_model_filepath = str(target)
        options.enable_mem_pattern = False
        options.log_severity_level = 3
        session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
        del session
        if not target.is_file():
            raise RuntimeError(f'ONNX Runtime did not write the {level} graph.')
        paths.append(target)
    return operator_config(paths)


def engine_samples(model: Path):
    import numpy as np
    sys.path.insert(0, str(ROOT / 'src'))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from audio_similarity_grouper.audio import OnnxYamnetEngine
    from tools.convert_yamnet_to_onnx import test_signals
    for reserve in (False, True):
        engine = OnnxYamnetEngine(model, reserve_memory=reserve)
        engine.load()
        for label, wav in test_signals():
            yield f'arena={reserve}: {label}', engine.embed(np.ascontiguousarray(wav, dtype=np.float32))
        del engine


def write_reference(model: Path, path: Path):
    import numpy as np
    samples = list(engine_samples(model))
    labels, vectors = zip(*samples)
    np.savez(path, labels=np.asarray(labels), vectors=np.stack(vectors))


def compare_reference(model: Path, reference: Path) -> dict:
    import numpy as np
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tools.compare_yamnet_models import compare
    with np.load(reference, allow_pickle=False) as data:
        labels, vectors = data['labels'], data['vectors']
    samples = list(engine_samples(model))
    if len(samples) != len(labels) or not samples:
        raise RuntimeError('Different reference and candidate signal counts.')
    worst_rel, lowest_cos, bit_identical = 0.0, 1.0, 0
    for i, (label, vector) in enumerate(samples):
        if label != labels[i]:
            raise RuntimeError('Different reference and candidate signal order.')
        changed, _, rel, _, cos, ok = compare(vectors[i], vector, 1e-3, 0.99999)
        print(f'  [ORT] {label}: relative={rel:.9g}, cosine={cos:.12f}, changed={changed}/1024', flush=True)
        if not ok:
            raise RuntimeError(f'Reduced ONNX Runtime exceeds YAMNet embedding tolerance: {label}')
        bit_identical += int(changed == 0)
        worst_rel, lowest_cos = max(worst_rel, rel), min(lowest_cos, cos)
    result = {'samples': len(samples), 'bit_identical': bit_identical,
              'max_relative_error': worst_rel, 'min_cosine': lowest_cos}
    print(f'  [ORT] Validation: {result}', flush=True)
    return result


def wheel_native_hashes(wheel: Path):
    """Prove that the candidate, rather than a same-version official wheel, was installed."""
    with zipfile.ZipFile(wheel) as archive:
        names = [name for name in archive.namelist()
                 if name.startswith('onnxruntime/capi/') and name.lower().endswith(('.pyd', '.dll'))]
        if not any(name.lower().endswith('.pyd') for name in names):
            raise RuntimeError('The candidate wheel has no Windows ONNX Runtime Python extension.')
        return {name: hashlib.sha256(archive.read(name)).hexdigest() for name in sorted(names)}


def cache_key(config: str, version: str, numpy_version: str) -> str:
    inputs = [config, version, numpy_version, sys.implementation.cache_tag, sysconfig.get_platform(),
              sha256(Path(__file__))]
    return hashlib.sha256('\0'.join(inputs).encode()).hexdigest()


def cached_wheel(directory: Path, version: str) -> Path | None:
    try:
        info = json.loads((directory / 'wheel.json').read_text(encoding='utf-8'))
        name = info['wheel']
        if Path(name).name != name or not name.startswith(f'onnxruntime-{version}-') or not name.endswith('.whl'):
            return None
        path = directory / name
        if sha256(path) == info['sha256']:
            wheel_native_hashes(path)
            return path
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, zipfile.BadZipFile):
        pass
    return None


def parse_environment(output: str) -> dict[str, str]:
    """Read Unicode cmd.exe SET output, ignoring drive-local pseudo variables."""
    return {key.upper(): value for line in output.splitlines()
            if '=' in line and not line.startswith('=')
            for key, value in (line.split('=', 1),) if key}


def capture_msvc_environment(vcvars: Path, work: Path, env: dict[str, str]) -> dict[str, str]:
    """Use a short CMD wrapper, not an inline command with nested Windows quotes."""
    env = dict(env)
    env['ASG_VCVARS64'] = str(vcvars)
    script = work / 'msvc-env.cmd'
    script.write_bytes(b'@echo off\r\n'
                       b'call "%ASG_VCVARS64%" >nul\r\n'
                       b'if errorlevel 1 exit /b %errorlevel%\r\n'
                       b'set\r\n')
    # The relative script name contains neither whitespace nor quotes. The
    # absolute vcvars path is expanded by CMD inside the batch file, never
    # escaped by Python's Windows subprocess argument serialization.
    output = subprocess.check_output(
        [env.get('COMSPEC', 'cmd.exe'), '/d', '/u', '/v:off', '/c', r'.\msvc-env.cmd'],
        cwd=work, env=env, encoding='utf-16-le')
    activated = parse_environment(output)
    activated.pop('ASG_VCVARS64', None)
    return activated


def msvc_environment(work: Path) -> dict[str, str]:
    """Reuse or activate an installed x64 Visual C++ toolchain in subprocesses only."""
    env = {key.upper(): value for key, value in os.environ.items()}
    if (env.get('VSCMD_ARG_TGT_ARCH', '').lower() in ('x64', 'amd64')
            and env.get('INCLUDE') and env.get('LIB')
            and shutil.which('cl.exe', path=env.get('PATH', ''))):
        return env
    vswhere = shutil.which('vswhere.exe', path=env.get('PATH', ''))
    if vswhere is None:
        candidate = (Path(env.get('PROGRAMFILES(X86)', r'C:\Program Files (x86)')) /
                     'Microsoft Visual Studio' / 'Installer' / 'vswhere.exe')
        if candidate.is_file():
            vswhere = str(candidate)
    if vswhere is None:
        raise RuntimeError('Visual Studio Installer (vswhere.exe) was not found. Use an x64 Developer Command Prompt.')
    install = subprocess.check_output([vswhere, '-latest', '-products', '*', '-prerelease', '-requires',
                                       'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                                       '-property', 'installationPath', '-utf8'], encoding='utf-8').strip()
    vcvars = Path(install) / 'VC' / 'Auxiliary' / 'Build' / 'vcvars64.bat'
    if not install or not vcvars.is_file():
        raise RuntimeError('Visual Studio x64 C++ build tools were not found.')
    print(f'  [ORT] Activating MSVC x64: {vcvars}', flush=True)
    activated = capture_msvc_environment(vcvars, work, env)
    if (activated.get('VSCMD_ARG_TGT_ARCH', '').lower() not in ('x64', 'amd64')
            or not activated.get('INCLUDE') or not activated.get('LIB')
            or not shutil.which('cl.exe', path=activated.get('PATH', ''))):
        raise RuntimeError('Visual Studio did not initialize an x64 MSVC build environment.')
    return activated


@contextmanager
def short_native_workspace(temp_root: Path):
    """Use a real, private temporary directory; never create a filesystem alias."""
    from build import windows_extended_path
    root = temp_root.absolute()
    cleanup_root = windows_extended_path(str(root)) if os.name == 'nt' else str(root)
    temporary = tempfile.TemporaryDirectory(prefix='asg-', dir=cleanup_root)
    work = root / Path(temporary.name).name
    try:
        print(f'  [ORT] Native temporary directory: {work}', flush=True)
        yield work
    finally:
        try:
            temporary.cleanup()
        except OSError as exc:
            print(f'  [WARN] Could not remove native temporary directory {work}: {exc}', flush=True)


def native_build_options(output: Path, config: Path) -> list[str]:
    return ['--build_dir', str(output), '--config', 'Release', '--cmake_generator', 'Ninja',
            '--build_wheel', '--parallel', str(max(1, os.cpu_count() or 1)), '--skip_tests',
            '--skip_submodule_sync', '--skip_pip_install', '--include_ops_by_config', str(config),
            '--cmake_extra_defines', 'CMAKE_OBJECT_PATH_MAX=128',
            'onnxruntime_BUILD_UNIT_TESTS=OFF',
            'CMAKE_MSVC_DEBUG_INFORMATION_FORMAT=$<$<CONFIG:Debug,RelWithDebInfo>:ProgramDatabase>']


def ninja_object_targets(targets: str) -> list[str]:
    # Ninja prints "path: rule"; a drive-letter colon is not the separator.
    return [name for line in targets.splitlines() if ': ' in line
            for name in [line.rsplit(': ', 1)[0]] if name.lower().endswith('.obj')]


def preflight_native_objects(output: Path):
    """Check real generated output paths and compile the previously failing TU first."""
    release = output / 'Release'
    ninja = shutil.which('ninja')
    if ninja is None:
        raise RuntimeError('Ninja was not found in the isolated native build environment.')
    targets = subprocess.check_output([ninja, '-C', str(release), '-t', 'targets', 'all'],
                                      text=True, encoding='utf-8', errors='replace')
    objects = ninja_object_targets(targets)
    if not objects:
        raise RuntimeError('No C++ object targets found in the configured Ninja build.')
    # Check both the configured and resolved filesystem paths.
    physical_release = release.resolve()
    longest = max(len(str(base / name)) for name in objects for base in (release, physical_release))
    print(f'  [ORT] Preflight: {len(objects)} object targets; longest output path: {longest} characters (including physical paths).', flush=True)
    if longest > 240:
        raise RuntimeError(f'Native object paths are still too long ({longest} characters); refusing the full build.')
    failing = [name for name in objects if 'onnxruntime_pybind11_state.dir/' in name.replace('\\', '/')
               and name.lower().endswith('delay_load_hook.cc.obj')]
    if failing:
        print('  [ORT] Preflight: compiling delay_load_hook.cc before the full native build.', flush=True)
        run([ninja, '-C', release, '-j', str(max(1, os.cpu_count() or 1)), *failing])
    else:
        print('  [ORT] Preflight: no separate Python delay-load-hook target in this source version.', flush=True)


def native_build_driver(source: Path, output: Path, config: Path):
    """Configure and build in the SAME uv process environment."""
    build_script = source / 'tools' / 'ci_build' / 'build.py'
    command = [sys.executable, '-B', str(build_script), *native_build_options(output, config)]
    # Explicit --update and --build avoid repeating CMake or changing Python paths
    # between phases. Both use the already resolved, isolated environment.
    run([*command, '--update'], cwd=source)
    preflight_native_objects(output)
    run([*command, '--build'], cwd=source)


def native_wheel(version: str, config: Path, work: Path, uv: str, python: str, uv_cache: Path):
    if not re.fullmatch(r'\d+\.\d+\.\d+', version):
        raise RuntimeError(f'No stable ONNX Runtime release tag for {version}.')
    env = msvc_environment(work)
    if not shutil.which('git', path=env.get('PATH', env.get('Path', ''))):
        raise RuntimeError('Git is required to build the reduced ONNX Runtime wheel.')
    # work is a child of the application cache, which is itself under system TEMP.
    # Use a short sibling of the cache, not the nested subprocess TEMP directory.
    with short_native_workspace(work.parent.parent) as short:
        local_config = short / 'ops.config'
        shutil.copy2(config, local_config)
        source, output = short / 'ort', short / 'out'
        native_temp = short / 'tmp'
        native_temp.mkdir()
        env = dict(env, TEMP=str(native_temp), TMP=str(native_temp), TMPDIR=str(native_temp))
        print(f'  [ORT] Free temporary disk space: {shutil.disk_usage(work).free / 2**30:.1f} GiB.', flush=True)
        run(['git', '-c', 'core.longpaths=true', 'clone', '--depth', '1', '--branch', f'v{version}',
             '--recurse-submodules', '--shallow-submodules', OFFICIAL_REPO, source], cwd=short, env=env)
        req = source / 'tools' / 'ci_build' / 'requirements' / 'pybind' / 'requirements.txt'
        args = [uv, 'run', '--no-project', '--isolated', '--no-config', '--no-python-downloads',
                '--cache-dir', uv_cache, '--python', python, '--with-requirements', req]
        for package in ('cmake', 'ninja', 'onnx', 'protobuf', 'jinja2', 'setuptools', 'wheel', 'pip'):
            args += ['--with', package]
        args += ['--', 'python', '-B', Path(__file__).absolute(), '--_native-driver',
                 source, output, local_config]
        # No --minimal_build, --disable_contrib_ops, fast-math, quantization or changes to YAMNet.
        run(args, cwd=source, env=env)
        wheels = sorted(output.rglob(f'onnxruntime-{version}-*win_amd64.whl'))
        if len(wheels) != 1:
            raise RuntimeError(f'Expected one native wheel for ONNX Runtime {version}; found {len(wheels)}.')
        # Preserve only the wheel in the caller-owned workspace before cleanup.
        wheel = work / wheels[0].name
        shutil.copy2(wheels[0], wheel)
        return wheel


def prepare(model: Path, stage: Path, cache: Path, uv: str, python: str, uv_cache: Path):
    import numpy as np
    import onnxruntime as ort
    if os.name != 'nt' or sysconfig.get_platform() != 'win-amd64':
        raise RuntimeError('The reduced ONNX Runtime builder supports Windows x64 only.')
    version = ort.__version__
    if not re.fullmatch(r'\d+\.\d+\.\d+', version):
        raise RuntimeError(f'No stable ONNX Runtime release tag for {version}.')
    model_hash = sha256(model)
    # Avoid a long native source/build path nested in the stage and its virtual environment.
    # Windows source trees can exceed MAX_PATH; keep the extended prefix for cleanup only.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from build import temporary_build_workspace
    with temporary_build_workspace(cache) as work:
        config = collect_config(model, work)
        config_path = work / 'ops.config'
        config_path.write_text(config, encoding='utf-8')
        key = cache_key(config, version, np.__version__)
        directory = cache / 'ort-wheels' / key
        wheel = cached_wheel(directory, version)
        if wheel is None:
            wheel = native_wheel(version, config_path, work, uv, python, uv_cache)
        else:
            print(f'  [ORT] Reusing cached reduced wheel: {wheel}', flush=True)
        candidate = stage / wheel.name
        shutil.copy2(wheel, candidate)
        hashes = wheel_native_hashes(candidate)
    write_reference(model, stage / REFERENCE)
    if sha256(model) != model_hash:
        raise RuntimeError('YAMNet changed while preparing the reduced runtime.')
    info = {'version': version, 'numpy_version': np.__version__, 'model_sha256': model_hash,
            'wheel': candidate.name, 'wheel_sha256': sha256(candidate), 'native': hashes,
            'cache_key': key, 'reference_sha256': sha256(stage / REFERENCE)}
    (stage / MANIFEST).write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(f'  [ORT] Candidate wheel: {candidate.name} ({candidate.stat().st_size / 2**20:.1f} MiB)', flush=True)


def load_manifest(stage: Path) -> dict:
    info = json.loads((stage / MANIFEST).read_text(encoding='utf-8'))
    wheel = stage / info['wheel']
    if (wheel.parent != stage or sha256(wheel) != info['wheel_sha256']
            or sha256(stage / REFERENCE) != info['reference_sha256']
            or wheel_native_hashes(wheel) != info['native']):
        raise RuntimeError('Reduced ONNX Runtime build manifest failed integrity validation.')
    return info


def verify_native_files(root: Path, info: dict):
    for name, digest in info['native'].items():
        path = root / name
        # Some PyInstaller versions place dependent DLLs in the root. The
        # Python extension must remain in its package; accept DLL relocation only.
        if not path.is_file() and path.suffix.lower() == '.dll':
            path = root / path.name
        if not path.is_file() or sha256(path) != digest:
            raise RuntimeError(f'Reduced ONNX Runtime binary missing or different: {name}')


def verify_installed(model: Path, stage: Path) -> dict:
    import numpy as np
    import onnxruntime as ort
    info = load_manifest(stage)
    if sha256(model) != info['model_sha256'] or ort.__version__ != info['version'] or np.__version__ != info['numpy_version']:
        raise RuntimeError('Model, ONNX Runtime or NumPy differs from the reference environment.')
    verify_native_files(Path(ort.__file__).resolve().parent.parent, info)
    if 'CPUExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('The candidate does not provide CPU inference.')
    return compare_reference(model, stage / REFERENCE)


def publish_cache(stage: Path, cache: Path):
    info = load_manifest(stage)
    key = info['cache_key']
    if not re.fullmatch(r'[0-9a-f]{64}', key):
        raise RuntimeError('Invalid reduced runtime cache key.')
    directory = cache / 'ort-wheels' / key
    directory.mkdir(parents=True, exist_ok=True)
    # The manifest is committed last; partial writes cannot be reused.
    with tempfile.TemporaryDirectory(prefix='publish-', dir=directory) as tmp:
        tmp = Path(tmp)
        wheel = tmp / info['wheel']
        shutil.copy2(stage / wheel.name, wheel)
        manifest = tmp / 'wheel.json'
        manifest.write_text(json.dumps({'wheel': wheel.name, 'sha256': info['wheel_sha256']}), encoding='utf-8')
        os.replace(wheel, directory / wheel.name)
        os.replace(manifest, directory / manifest.name)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--_native-driver':
        if len(sys.argv) != 5:
            raise RuntimeError('Invalid native build driver arguments.')
        native_build_driver(*(Path(value) for value in sys.argv[2:]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'stage', 'cache', 'uv-cache'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--uv', required=True)
    parser.add_argument('--python', required=True)
    args = parser.parse_args()
    prepare(args.model, args.stage, args.cache, args.uv, args.python, args.uv_cache)


if __name__ == '__main__':
    main()
