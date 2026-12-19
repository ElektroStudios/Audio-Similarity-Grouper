"""Regression tests for private scientific-wheel copies (no downloads)."""
from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import specialize_scientific as science


class ScientificSpecializationTests(unittest.TestCase):
    def test_function_import_is_deferred_without_rewriting_numerics_or_notices(self):
        original = '# Copyright notice\nfrom ._linprog_highs import _linprog_highs\n\ndef linprog(x):\n    """Docstring."""\n    return _linprog_highs(x) + 2\n'
        changed = science.defer_function_imports(original, science.SCIPY_IMPORTS['optimize/_linprog.py'])
        self.assertIsNotNone(changed)
        self.assertIn('# Copyright notice', changed)
        self.assertIn('    """Docstring."""\n    from ._linprog_highs import _linprog_highs\n    return _linprog_highs(x) + 2', changed)
        self.assertIsInstance(ast.parse(changed).body[0], ast.FunctionDef)

    def test_unknown_structure_or_global_use_is_not_modified(self):
        rules = science.SCIPY_IMPORTS['optimize/_linprog.py']
        self.assertIsNone(science.defer_function_imports('def linprog(x):\n    return x\n', rules))
        self.assertIsNone(science.defer_function_imports(
            'from ._linprog_highs import _linprog_highs\nother = _linprog_highs\ndef linprog(x):\n    return _linprog_highs(x)\n', rules))
        self.assertIsNone(science.defer_function_imports(
            'from ._linprog_highs import _linprog_highs; other = 1\ndef linprog(x):\n    return _linprog_highs(x)\n', rules))

    def test_cluster_exports_keep_kmeans_and_public_names(self):
        original = ('# SPDX-License-Identifier: BSD-3-Clause\n'
                    'from sklearn.cluster._kmeans import KMeans, MiniBatchKMeans\n'
                    'from sklearn.cluster._hdbscan.hdbscan import HDBSCAN\n'
                    '__all__ = ["KMeans", "MiniBatchKMeans", "HDBSCAN"]\n')
        changed = science.defer_cluster_exports(original)
        self.assertIsNotNone(changed)
        self.assertIn('# SPDX-License-Identifier: BSD-3-Clause', changed)
        self.assertIn('from sklearn.cluster._kmeans import KMeans, MiniBatchKMeans', changed)
        self.assertIn('__all__ = ["KMeans", "MiniBatchKMeans", "HDBSCAN"]', changed)
        self.assertIn('    if name == \'HDBSCAN\':\n        from sklearn.cluster._hdbscan.hdbscan import HDBSCAN', changed)
        self.assertIsNone(science.defer_cluster_exports(original + 'used = HDBSCAN\n'))

    def test_overlay_copies_wheel_layout_and_never_mutates_originals(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scipy, sklearn = root / 'scipy', root / 'sklearn'
            (scipy / 'optimize').mkdir(parents=True)
            (sklearn / 'cluster').mkdir(parents=True)
            (root / 'scipy.libs').mkdir()
            dll = root / 'scipy.libs/libscipy_openblas.dll'
            dll.write_bytes(b'original BLAS')
            for relative, rules in science.SCIPY_IMPORTS.items():
                lines = [f'from .{module} import {symbol}' for module, symbol, _ in rules]
                function = rules[0][2]
                lines += ['', f'def {function}(x):', '    return (' + ' + '.join(symbol + '(x)' for _, symbol, _ in rules) + ')']
                (scipy / relative).write_text('\n'.join(lines) + '\n', encoding='utf-8')
            (sklearn / 'cluster/__init__.py').write_text(
                'from sklearn.cluster._hdbscan.hdbscan import HDBSCAN\n__all__ = ["HDBSCAN"]\n', encoding='utf-8')
            originals = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
            destination = root / 'overlay'
            with patch.object(science, 'package_root', side_effect=lambda name: root / name):
                self.assertEqual(science.create_overlay(destination), ['scipy', 'sklearn'])
            self.assertEqual((destination / 'scipy.libs' / dll.name).read_bytes(), dll.read_bytes())
            self.assertNotEqual((destination / 'scipy/optimize/_linprog.py').read_bytes(),
                                (scipy / 'optimize/_linprog.py').read_bytes())
            self.assertTrue(all(path.read_bytes() == data for path, data in originals.items()))
            self.assertFalse((destination / 'scipy').is_symlink())
            self.assertFalse((destination / 'sklearn').is_symlink())
