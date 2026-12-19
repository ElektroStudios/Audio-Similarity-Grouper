"""Regression tests for the Windows OpenBLAS startup memory policy."""

import json
import multiprocessing
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest

from audio_similarity_grouper import selftest, startup

ROOT = Path(__file__).resolve().parents[1]
VARIABLES = ("OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS")


@pytest.mark.parametrize("argv, module_name, function_name", [
    ([], "audio_similarity_grouper.app", "main"),
    (["--self-test", "report.json"], "audio_similarity_grouper.selftest", "run_self_test"),
])
@pytest.mark.parametrize("cpu_count, expected", [(1, 1), (2, 2), (4, 4), (16, 4), (None, 1)])
def test_launcher_configures_openblas_before_dispatch(monkeypatch, argv, module_name, function_name,
                                                     cpu_count, expected):
    monkeypatch.setattr(os, "cpu_count", lambda: cpu_count)
    for name in VARIABLES:
        monkeypatch.setenv(name, "8")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("MKL_NUM_THREADS", "3")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "argv", [str(ROOT / "src/main.py"), *argv])
    monkeypatch.setattr(multiprocessing, "freeze_support", lambda: None)
    target = ModuleType(module_name)

    def dispatch(*args):
        assert [os.environ[name] for name in VARIABLES] == [str(expected)] * 2
        assert os.environ["OMP_NUM_THREADS"] == "2"
        assert os.environ["MKL_NUM_THREADS"] == "3"
        return 0

    setattr(target, function_name, dispatch)
    monkeypatch.setitem(sys.modules, module_name, target)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "src/main.py"), run_name="__main__")
    assert exc.value.code == 0


def test_non_windows_startup_does_not_change_thread_configuration(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv(VARIABLES[0], "4")
    monkeypatch.delenv(VARIABLES[1], raising=False)
    startup.configure_openblas_threads()
    assert os.environ[VARIABLES[0]] == "4"
    assert VARIABLES[1] not in os.environ


def test_openblas_limit_is_applied_before_loading_native_libraries():
    # A fresh process is essential: this suite imports NumPy in conftest.py.
    # Exercise the Windows policy on other platforms too, then restore the
    # actual platform before loading the native wheels installed there.
    script = '''
import json
import os
import sys
sys.path[:0] = json.loads(sys.argv[1])
assert "numpy" not in sys.modules and "scipy" not in sys.modules
from audio_similarity_grouper.startup import configure_openblas_threads, openblas_thread_limit
platform = sys.platform
sys.platform = "win32"
configure_openblas_threads()
assert os.environ["OPENBLAS_NUM_THREADS"] == str(openblas_thread_limit())
assert os.environ["OPENBLAS_DEFAULT_NUM_THREADS"] == str(openblas_thread_limit())
sys.platform = platform
import numpy
import scipy.linalg
from threadpoolctl import threadpool_info
print(json.dumps([p for p in threadpool_info() if p.get("internal_api") == "openblas"]))
'''
    env = dict(os.environ, OPENBLAS_NUM_THREADS="8", OPENBLAS_DEFAULT_NUM_THREADS="8",
               PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH")))))
    # Do not execute sitecustomize or .pth startup code: a site hook may
    # import NumPy before the test script. Reuse the resolved package paths
    # from pytest (including uv's isolated environment paths).
    paths = json.dumps([str(ROOT / "src"), *sys.path])
    result = subprocess.run([sys.executable, "-B", "-S", "-c", script, paths], env=env, cwd=ROOT,
                            capture_output=True, text=True, timeout=60, check=True)
    pools = json.loads(result.stdout)
    if not pools:
        pytest.skip("The installed NumPy/SciPy wheels do not expose OpenBLAS.")
    assert all(1 <= pool["num_threads"] <= startup.openblas_thread_limit() for pool in pools), pools


@pytest.mark.parametrize("cpu_count, counts, valid", [
    (16, [4, 4], True), (16, [1, 4], True), (2, [2, 2], True),
    (1, [1, 1], True), (None, [1, 1], True), (16, [4, 8], False),
    (2, [2, 4], False), (16, [0], False), (16, [None], False),
])
def test_self_test_checks_actual_native_thread_counts(monkeypatch, cpu_count, counts, valid):
    monkeypatch.setattr(os, "cpu_count", lambda: cpu_count)
    limit = startup.openblas_thread_limit()
    for name in VARIABLES:
        monkeypatch.setenv(name, str(limit))
    pools = [{"internal_api": "openblas", "num_threads": n} for n in counts]
    pools.append({"internal_api": "openmp", "num_threads": 8})
    with patch("threadpoolctl.threadpool_info", return_value=pools):
        if valid:
            assert selftest._check_openblas_threads() == {
                "libraries": len(counts), "thread_limit": limit, "threads": counts,
            }
        else:
            with pytest.raises(RuntimeError, match=f"Expected 1 to {limit} threads"):
                selftest._check_openblas_threads()


def test_self_test_detects_missing_startup_configuration(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    monkeypatch.setenv(VARIABLES[0], "4")
    monkeypatch.setenv(VARIABLES[1], "1")
    with pytest.raises(RuntimeError, match="startup environment"):
        selftest._check_openblas_threads()
