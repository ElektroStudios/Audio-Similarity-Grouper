"""Defer unused eager imports in private copies of scientific wheels.

Only import placement changes: no numerical code, native binaries or installed
packages are edited. The caller must compare the original and copied packages
and block unused imports before using the copies for packaging.
"""
from __future__ import annotations

import ast
import importlib.util
import shutil
import textwrap
from pathlib import Path


# Exact source module, imported symbol and function that uses it. If a future
# version changes the structure, do not guess at a replacement.
SCIPY_IMPORTS = {
    'optimize/_linprog.py': (
        ('_linprog_highs', '_linprog_highs', 'linprog'),
    ),
    'optimize/_milp.py': (
        ('_highspy._highs_wrapper', '_highs_wrapper', 'milp'),
        ('_linprog_highs', '_highs_to_scipy_status_message', 'milp'),
    ),
}
# Keep all public names and __all__; load other clustering estimators only when
# explicitly requested. KMeans and MiniBatchKMeans are deliberately not listed.
CLUSTER_MODULES = frozenset({
    'sklearn.cluster._affinity_propagation', 'sklearn.cluster._agglomerative',
    'sklearn.cluster._bicluster', 'sklearn.cluster._birch',
    'sklearn.cluster._bisect_k_means', 'sklearn.cluster._dbscan',
    'sklearn.cluster._hdbscan.hdbscan', 'sklearn.cluster._mean_shift',
    'sklearn.cluster._optics', 'sklearn.cluster._spectral',
})


def whole_line_import(source_lines, node):
    """Reject statements sharing a line with other code; keep original comments."""
    if node.col_offset != 0:
        return False
    last = source_lines[node.end_lineno - 1].encode('utf-8')[node.end_col_offset:].decode('utf-8').strip()
    return not last or last.startswith('#')


def defer_function_imports(source: str, rules) -> str | None:
    """Move exact imports into their sole consuming functions, or leave unchanged."""
    tree = ast.parse(source)
    moves = {}
    lines = source.splitlines(keepends=True)
    for module, symbol, function in rules:
        imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
                   and node.level == 1 and node.module == module
                   and len(node.names) == 1 and node.names[0].name == symbol
                   and node.names[0].asname is None]
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name == function]
        if len(imports) != 1 or len(functions) != 1 or not whole_line_import(lines, imports[0]):
            return None
        target = functions[0]
        body_nodes = {node for statement in target.body for node in ast.walk(statement)}
        references = [node for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == symbol]
        if not references or any(node not in body_nodes or not isinstance(node.ctx, ast.Load)
                                 for node in references):
            return None
        # Keep docstrings and the exact implementation. Avoid changes in function
        # signatures, decorators, defaults or nested scopes with different bindings.
        if any(isinstance(node, (ast.Global, ast.Nonlocal)) and symbol in node.names
               for node in body_nodes):
            return None
        if any(isinstance(node, ast.arg) and node.arg == symbol for node in ast.walk(target)):
            return None
        moves.setdefault(target, []).append(imports[0])
    removed, insertions = set(), {}
    for target, imports in moves.items():
        position = int(ast.get_docstring(target, clean=False) is not None)
        if position >= len(target.body):
            return None
        first = target.body[position]
        if first.lineno == target.lineno or first.col_offset == 0:
            return None
        line = first.lineno - 1
        indent = lines[line][:len(lines[line]) - len(lines[line].lstrip())]
        insertions[line] = []
        for statement in imports:
            start, end = statement.lineno - 1, statement.end_lineno
            removed.update(range(start, end))
            insertions[line].append(textwrap.indent(''.join(lines[start:end]).rstrip() + '\n', indent))
    result = ''.join(''.join(insertions.get(i, [])) + (line if i not in removed else '')
                     for i, line in enumerate(lines))
    ast.parse(result)
    return result


def defer_cluster_exports(source: str) -> str | None:
    """Make only known re-exports lazy; retain their normal API on demand."""
    tree = ast.parse(source)
    if any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == '__getattr__'
           for node in tree.body):
        return None
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.level == 0 and node.module in CLUSTER_MODULES]
    if not imports or any(alias.name == '*' or alias.asname for node in imports for alias in node.names):
        return None
    names = {alias.name for node in imports for alias in node.names}
    all_assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == '__all__' for target in node.targets)]
    if len(all_assignments) != 1:
        return None
    try:
        exported = ast.literal_eval(all_assignments[0].value)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(exported, (tuple, list)) or not all(isinstance(name, str) for name in exported) or not names.issubset(exported):
        return None
    if any(isinstance(node, ast.Name) and node.id in names for node in ast.walk(tree)):
        return None  # not just re-exports in this version
    source_lines = source.splitlines(keepends=True)
    if any(not whole_line_import(source_lines, node) for node in imports):
        return None
    removed = {i for node in imports for i in range(node.lineno - 1, node.end_lineno)}
    # Use ordinary imports so PyInstaller can still discover any estimator that
    # the runtime probe does NOT approve for exclusion.
    lines = ['def __getattr__(name):']
    for node in imports:
        for alias in node.names:
            lines += [f'    if name == {alias.name!r}:',
                      f'        from {node.module} import {alias.name}',
                      f'        globals()[name] = {alias.name}', f'        return {alias.name}']
    lines += ['    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")',
              '', 'def __dir__():', '    return sorted(set(globals()) | set(__all__))']
    if any(isinstance(node, ast.FunctionDef) and node.name == '__dir__' for node in tree.body):
        return None
    result = ''.join(line for i, line in enumerate(source_lines) if i not in removed)
    result += '\n\n' + '\n'.join(lines) + '\n'
    ast.parse(result)
    return result


def package_root(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise RuntimeError(f'Cannot locate the installed {name} package.')
    return Path(spec.origin).parent


def create_overlay(destination: Path) -> list[str]:
    """Copy only packages with recognized import layouts. Never edit originals."""
    plan = {}
    scipy = package_root('scipy')
    scipy_updates = {}
    for relative, rules in SCIPY_IMPORTS.items():
        path = scipy / relative
        if not path.is_file():
            break
        replacement = defer_function_imports(path.read_text(encoding='utf-8'), rules)
        if replacement is None:
            break
        scipy_updates[relative] = replacement
    else:
        plan['scipy'] = (scipy, scipy_updates, ('scipy.libs',))
    sklearn = package_root('sklearn')
    cluster = sklearn / 'cluster/__init__.py'
    if cluster.is_file():
        replacement = defer_cluster_exports(cluster.read_text(encoding='utf-8'))
        if replacement is not None:
            plan['sklearn'] = (sklearn, {'cluster/__init__.py': replacement}, ('scikit_learn.libs', 'sklearn.libs'))
    if not plan:
        return []
    destination.mkdir()
    for package, (source, updates, libraries) in plan.items():
        shutil.copytree(source, destination / package, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for directory in libraries:
            original = source.parent / directory
            if original.is_dir():
                shutil.copytree(original, destination / directory)
        for relative, contents in updates.items():
            (destination / package / relative).write_text(contents, encoding='utf-8')
    return sorted(plan)
