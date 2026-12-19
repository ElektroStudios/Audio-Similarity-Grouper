"""Launcher script for Audio Similarity Grouper (also used as the PyInstaller entry point)."""

import multiprocessing
import sys

if __name__ == "__main__":
    from audio_similarity_grouper.startup import configure_openblas_threads

    configure_openblas_threads()
    multiprocessing.freeze_support()
    if len(sys.argv) >= 2 and sys.argv[1] == "--self-test":
        # Headless installation check used by build.py: no window, JSON report, exit code 0 = OK.
        from audio_similarity_grouper.selftest import run_self_test
        sys.exit(run_self_test(sys.argv[2] if len(sys.argv) > 2 else None))
    from audio_similarity_grouper.app import main
    sys.exit(main())
