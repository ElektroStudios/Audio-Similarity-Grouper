"""Compare two YAMNet ONNX files using the original ASG inference pipeline.

Save this script in the original repository's tools/ directory. Run it with
that repository's existing runtime dependencies (NumPy and ONNX Runtime).
Run without arguments to select the two model paths interactively.
No TensorFlow conversion, package installation or database modification occurs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def describe(path):
    print(f'  File: {path}')
    print(f'  SHA-256: {sha256(path)}')
    print(f'  Size: {path.stat().st_size:,} bytes')
    sidecar = path.with_suffix('.onnx.json')
    if sidecar.is_file():
        try:
            data = json.loads(sidecar.read_text(encoding='utf-8-sig'))
            for key in ('source_model_id', 'opset', 'tensorflow_version',
                        'tf2onnx_version', 'onnxruntime_version', 'created'):
                print(f'  {key}: {data.get(key, "unknown")}')
        except (OSError, ValueError, AttributeError) as exc:
            print(f'  WARNING: Cannot read metadata: {exc}')
    else:
        print('  Metadata: not found (optional)')


def compare(a, b, max_rel_diff, min_cosine):
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != (1024,) or b.shape != (1024,):
        raise ValueError(f'Expected two 1024-D embeddings, got {a.shape} and {b.shape}')
    if a.dtype != np.float32 or b.dtype != np.float32:
        raise ValueError(f'Expected float32 embeddings, got {a.dtype} and {b.dtype}')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Non-finite embedding values')
    changed = int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))
    x, y = a.astype(np.float64), b.astype(np.float64)
    d = x - y
    maximum = float(np.max(np.abs(d)))
    relative = maximum / (float(np.max(np.abs(x))) + 1e-12)
    rmse = float(np.sqrt(np.mean(d * d)))
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    if nx == 0 or ny == 0:
        cosine = 1.0 if nx == ny else 0.0
    else:
        cosine = max(-1.0, min(1.0, float(np.dot(x, y) / (nx * ny))))
    return changed, maximum, relative, rmse, cosine, relative <= max_rel_diff and cosine >= min_cosine


def ask_model(label, default=None):
    """Accept paths pasted or dragged into a Windows console, including quoted paths."""
    while True:
        print(f"\n{label}")
        if default is not None and default.is_file():
            print(f"  Press Enter to use: {default}")
        raw = input("  ONNX file path: ").strip()
        if not raw and default is not None and default.is_file():
            return default
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ('"', "'"):
            raw = raw[1:-1]
        if raw:
            path = Path(os.path.expandvars(raw)).expanduser()
            if path.is_file() and path.suffix.lower() == '.onnx':
                return path
        print("  File not found or not an .onnx file. Try again.")


def find_candidate(root, here, reference, cwd=None):
    """Find the compiled model first, then source and adjacent models."""
    cwd = Path.cwd() if cwd is None else Path(cwd)
    reference = Path(reference).resolve()
    candidates = (
        root / 'dist' / 'AudioSimilarityGrouper' / '_internal' / 'assets' / 'yamnet.onnx',
        root / 'dist' / 'AudioSimilarityGrouper' / 'assets' / 'yamnet.onnx',
        root / 'assets' / 'yamnet.onnx',
        here / 'yamnet.onnx',
        cwd / 'yamnet.onnx',
        root / 'yamnet.onnx',
    )
    for path in candidates:
        if path.is_file() and path.resolve() != reference:
            return path.resolve()
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path, nargs='?', help='Original/released ONNX file')
    p.add_argument('candidate', type=Path, nargs='?', help='Newly compiled ONNX file')
    p.add_argument('--audio', type=Path, nargs='+', default=[],
                   help='Optional real audio files, processed by ASG with default analysis settings')
    p.add_argument('--max-rel-diff', type=float, default=1e-3,
                   help='Maximum relative error (default: original converter threshold, 0.001)')
    p.add_argument('--min-cosine', type=float, default=0.99999,
                   help='Minimum cosine similarity (default: original converter threshold)')
    p.add_argument('--require-bit-identical', action='store_true',
                   help='Fail if any float32 embedding bit differs, even within tolerance')
    args = p.parse_args(argv)
    if not math.isfinite(args.max_rel_diff) or args.max_rel_diff < 0:
        p.error('--max-rel-diff must be finite and nonnegative')
    if not math.isfinite(args.min_cosine) or not -1 <= args.min_cosine <= 1:
        p.error('--min-cosine must be between -1 and 1')
    try:
        here = Path(__file__).resolve().parent
        root = here.parent if (here.parent / 'src' / 'audio_similarity_grouper').is_dir() else here
        if not (root / 'src' / 'audio_similarity_grouper').is_dir():
            raise RuntimeError('Save this script in tools/ or the root of the original ASG repository.')
        if args.reference is None:
            install_root = Path(os.environ.get('ProgramFiles', r'C:\Program Files'))
            args.reference = ask_model('1. Original ONNX model', install_root / 'ElektroStudios' /
                                       'Audio Similarity Grouper' / '_internal' / 'assets' / 'yamnet.onnx')
        if args.candidate is None:
            args.candidate = ask_model('2. Newly compiled ONNX model',
                                       find_candidate(root, here, args.reference))
        sys.path.insert(0, str(root / 'src'))
        sys.path.insert(0, str(root / 'tools'))
        import numpy as np
        import onnxruntime as ort
        from convert_yamnet_to_onnx import test_signals
        from audio_similarity_grouper.audio import OnnxYamnetEngine, load_and_normalize_audio
        from audio_similarity_grouper.cache_db import AudioParams
        from audio_similarity_grouper.settings import AppSettings

        a_path, b_path = args.reference.resolve(strict=True), args.candidate.resolve(strict=True)
        print(f'NumPy: {np.__version__} | ONNX Runtime: {ort.__version__} | CPUExecutionProvider')
        print('\nREFERENCE'); describe(a_path)
        print('\nCANDIDATE'); describe(b_path)
        print(f'\nModel file SHA-256 identical: {sha256(a_path) == sha256(b_path)}')
        print(f'Tolerance: relative error <= {args.max_rel_diff:g}; cosine >= {args.min_cosine:g}')
        # Use the actual ASG engine, with its normal graph optimization and pooling.
        # Disable the optional memory arena for both models to limit memory use.
        ref = OnnxYamnetEngine(a_path, reserve_memory=False)
        new = OnnxYamnetEngine(b_path, reserve_memory=False)
        ref.load(); new.load()
        params = AudioParams.from_settings(AppSettings())

        def samples():
            yield from test_signals()
            for audio_path in args.audio:
                path = audio_path.resolve(strict=True)
                yield str(path), load_and_normalize_audio(path, params)

        n = identical = passed = 0
        worst_rel = worst_abs = 0.0
        lowest_cos = 1.0
        for label, waveform in samples():
            waveform = np.ascontiguousarray(waveform, dtype=np.float32)
            if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
                raise ValueError(f'Invalid input waveform: {label}')
            # Both models see precisely the same waveform. Copy protects against mutation.
            result = compare(ref.embed(waveform.copy()), new.embed(waveform.copy()),
                             args.max_rel_diff, args.min_cosine)
            changed, maximum, relative, rmse, cosine, ok = result
            n += 1
            identical += int(changed == 0)
            passed += int(ok)
            worst_rel, worst_abs = max(worst_rel, relative), max(worst_abs, maximum)
            lowest_cos = min(lowest_cos, cosine)
            status = 'BIT-IDENTICAL' if changed == 0 else ('WITHIN TOLERANCE' if ok else 'FAIL')
            print(f'\n[{status}] {label}', flush=True)
            print(f'  Different float32 values: {changed:,}/1,024')
            print(f'  Max absolute error: {maximum:.12g} | Max relative error: {relative:.12g}')
            print(f'  RMSE: {rmse:.12g} | Cosine: {cosine:.15f}', flush=True)
        if n == 0:
            raise RuntimeError('No samples were tested')
        print('\nSUMMARY')
        print(f'  Bit-identical embeddings: {identical}/{n}')
        print(f'  Within numerical tolerance: {passed}/{n}')
        print(f'  Worst absolute error: {worst_abs:.12g}')
        print(f'  Worst relative error: {worst_rel:.12g}')
        print(f'  Lowest cosine similarity: {lowest_cos:.15f}')
        if identical == n:
            print('RESULT: BIT-IDENTICAL ON ALL TESTED SAMPLES')
        elif passed == n:
            print('RESULT: NUMERICALLY EQUIVALENT WITHIN TOLERANCE ON TESTED SAMPLES')
        else:
            print('RESULT: NUMERICAL DIFFERENCES EXCEED TOLERANCE')
        return 0 if (identical == n if args.require_bit_identical else passed == n) else 1
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    interactive = len(sys.argv) == 1
    try:
        exit_code = main()
    except KeyboardInterrupt:
        print('\nCancelled.')
        exit_code = 130
    if interactive:
        try:
            input('\nPress Enter to exit...')
        except (EOFError, KeyboardInterrupt):
            pass
    sys.exit(exit_code)
