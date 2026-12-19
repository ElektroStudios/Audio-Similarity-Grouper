"""Process-local initialization before loading native scientific libraries."""

import os
import sys


def openblas_thread_limit() -> int:
    """Cap BLAS parallelism at four logical processors, or fewer on small CPUs."""
    return min(4, os.cpu_count() or 1)


def configure_openblas_threads() -> None:
    """Avoid excessive OpenBLAS buffer commitments on Windows.

    Both NumPy and SciPy may load their own OpenBLAS runtime. Set the limit
    before either DLL is loaded. Do not limit OpenMP, inference or decoding.
    """
    if sys.platform == "win32":
        threads = str(openblas_thread_limit())
        os.environ["OPENBLAS_NUM_THREADS"] = threads
        os.environ["OPENBLAS_DEFAULT_NUM_THREADS"] = threads
