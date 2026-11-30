"""Allows 'python -m audio_similarity_grouper'."""

import sys

from .app import main

if __name__ == "__main__":
    sys.exit(main())
