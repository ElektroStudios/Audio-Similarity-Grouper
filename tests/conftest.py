"""Shared pytest fixtures: headless Qt, synthetic music library and a mocked YAMNet pipeline."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

if os.name != "nt" and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from audio_similarity_grouper.audio import SilentTrackError  # noqa: E402
from audio_similarity_grouper.settings import AppSettings  # noqa: E402

EMB_DIM = 1024
N_GENRES = 3


def _genre_centers() -> np.ndarray:
    rng = np.random.default_rng(1234)
    return rng.normal(0.0, 1.0, size=(N_GENRES, EMB_DIM)).astype(np.float32) * 6.0


GENRE_CENTERS = _genre_centers()


def fake_decoder(path: Path, params):
    """Mocked audio decoding: reads a marker from the fake file and returns a 1,024-D 'waveform'."""
    data = Path(path).read_bytes()
    if data.startswith(b"SILENT"):
        raise SilentTrackError("Audio track contains only silence after trimming.")
    if data.startswith(b"CORRUPT"):
        raise ValueError("Could not decode audio stream (mocked).")
    genre = int(data[1:2]) if data[:1] == b"G" else 0
    seed = int.from_bytes(Path(path).name.encode("utf-8")[:8].ljust(8, b"\0"), "little") % (2 ** 32)
    noise = np.random.default_rng(seed).normal(0.0, 0.5, EMB_DIM).astype(np.float32)
    return (GENRE_CENTERS[genre] + noise).astype(np.float32)


class FakeEmbedder:
    """Mocked YAMNet model: the 'waveform' already is the embedding."""
    loads = 0

    def __init__(self, model_id: str):
        self.model_id = model_id

    def load(self) -> None:
        FakeEmbedder.loads += 1

    def embed(self, waveform):
        return np.asarray(waveform, dtype=np.float32)


def write_track(folder: Path, name: str, genre: int = 0, size_pad: int = 0, marker: bytes | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    payload = marker if marker is not None else b"G" + str(genre).encode()
    p.write_bytes(payload + b"\0" * (64 + size_pad))
    return p


@pytest.fixture
def music_dir(tmp_path: Path) -> Path:
    """A synthetic library: 3 genres x 8 tracks, nested folders and mixed-case extensions."""
    root = tmp_path / "Music"
    for g in range(N_GENRES):
        for i in range(8):
            sub = root / f"Genre{g}" if i % 2 else root
            ext = ".mp3" if i % 3 else ".FLAC"
            write_track(sub, f"Artist {g} - Song {i:02d}{ext}", genre=g, size_pad=g * 10 + i)
    return root


@pytest.fixture
def settings(tmp_path: Path, music_dir: Path) -> AppSettings:
    return AppSettings(
        input_dir=str(music_dir),
        output_dir=str(tmp_path / "Output"),
        cache_db_path=str(tmp_path / "db" / "yamnet_embeddings_cache.db"),
        backup_enabled=False,
        fixed_k=3,
        autok_min=2,
        autok_max=6,
        autok_step=1,
        autok_sample_size=0,
        decode_workers=2,
        commit_batch_size=5,
        prevent_sleep=False,
        # Most tests use file-name keys (readable keys in assertions); BLAKE3, the default for new
        # installations, and the other content hashes have their own tests.
        cache_key_mode="alnum_and_ascii_dash_only",
    )


@pytest.fixture
def fake_embedder():
    return FakeEmbedder


@pytest.fixture
def decoder():
    return fake_decoder
