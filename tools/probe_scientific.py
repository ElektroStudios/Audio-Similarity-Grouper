"""Conservative scientific-package exclusions for the frozen application only.

Test the actual resolved versions in fresh processes. No runtime library is
modified; PyInstaller's dependency graph and native hooks remain authoritative.
"""
from __future__ import annotations

import argparse
import importlib.abc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Optional high-level APIs, not underlying BLAS, OpenMP, sparse/linear algebra,
# distance calculation, numerical kernels, or shared private utilities.
CANDIDATES = (
    'scipy.datasets', 'scipy.odr', 'scipy.io', 'scipy.ndimage', 'scipy.fftpack',
    'sklearn.datasets', 'sklearn.ensemble', 'sklearn.tree', 'sklearn.svm',
    'sklearn.neural_network', 'sklearn.gaussian_process', 'sklearn.cross_decomposition',
    'sklearn.naive_bayes', 'sklearn.discriminant_analysis', 'sklearn.feature_extraction',
    'sklearn.feature_selection', 'sklearn.calibration', 'sklearn.semi_supervised',
    'sklearn.inspection', 'sklearn.manifold', 'sklearn.impute',
    'sklearn.experimental', 'sklearn.mixture', 'sklearn.compose',
)


def within(module, package):
    return module == package or module.startswith(package + '.')


def select_candidates(loaded):
    return [candidate for candidate in CANDIDATES
            if not any(within(module, candidate) for module in loaded)]


class ExcludeFinder(importlib.abc.MetaPathFinder):
    def __init__(self, names):
        self.names = tuple(names)

    def find_spec(self, fullname, path=None, target=None):
        if any(within(fullname, name) for name in self.names):
            raise ModuleNotFoundError(f'Excluded from scientific packaging: {fullname}', name=fullname)
        return None


def probe(exclusions=()):
    if str(ROOT / 'src') not in sys.path:
        sys.path.insert(0, str(ROOT / 'src'))
    finder = ExcludeFinder(exclusions)
    if any(within(module, name) for module in sys.modules for name in exclusions):
        raise RuntimeError('The scientific probe must start in a clean process.')
    sys.meta_path.insert(0, finder)
    try:
        from audio_similarity_grouper.selftest import _check_clustering
        result = _check_clustering()
        return {'result': result, 'loaded': sorted(sys.modules)}
    finally:
        sys.meta_path.remove(finder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--exclude', nargs='*', default=[])
    args = parser.parse_args()
    if set(args.exclude) - set(CANDIDATES):
        parser.error('Invalid scientific exclusion.')
    args.output.write_text(json.dumps(probe(args.exclude), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
