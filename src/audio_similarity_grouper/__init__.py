"""
Audio Similarity Grouper
========================

Desktop application that organizes music collections by acoustic similarity
using Google's YAMNet audio embeddings, K-Means clustering, a resumable SQLite
fingerprint database and automatic estimation of the best number of folders (Auto-K).
"""

import struct

APP_NAME = "Audio Similarity Grouper"
APP_VERSION = "1.0.1"
APP_AUTHOR = "ElektroStudios"
APP_ORGANIZATION = "ElektroStudios"
APP_URL = "https://github.com/ElektroStudios/Audio-Similarity-Grouper"
APP_DESCRIPTION = (
    "Organizes music collections into folders of acoustically similar files using YAMNet neural audio "
    "embeddings, K-Means clustering, a resumable SQLite fingerprint database and automatic estimation "
    "of the best number of folders (Auto-K)."
)
APP_ARCHITECTURE = f"{struct.calcsize('P') * 8}-bit"
APP_TITLE = f"{APP_NAME} {APP_VERSION} ({APP_ARCHITECTURE})"

__all__ = ["APP_NAME", "APP_VERSION", "APP_AUTHOR", "APP_ORGANIZATION", "APP_URL", "APP_DESCRIPTION",
           "APP_ARCHITECTURE", "APP_TITLE"]
