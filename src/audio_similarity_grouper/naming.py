"""
Database key generation (several key modes) and key-collision resolution.
Audio files are NEVER renamed: collisions are resolved only in the database keys.
"""

from __future__ import annotations

import hashlib
import os
import unicodedata
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .paths import to_standard_path

# ------------------------------------------------------------------ key modes
# These identifiers are stored in settings files and database configuration files: never change them.
KEY_MODE_FILENAME = "alnum_and_ascii_dash_only"
KEY_MODE_FILENAME_EXT = "filename_with_extension"
KEY_MODE_FULL_PATH = "full_path"
KEY_MODE_CRC32 = "crc32"
KEY_MODE_MD5 = "md5"
KEY_MODE_SHA1 = "sha1"
KEY_MODE_SHA256 = "sha256"
KEY_MODE_SHA512 = "sha512"
KEY_MODE_BLAKE2B = "blake2b"
KEY_MODE_BLAKE3 = "blake3"
KEY_MODE_XXH3_128 = "xxh3_128"
DEFAULT_KEY_MODE = KEY_MODE_BLAKE3

HASH_KEY_MODES = (KEY_MODE_CRC32, KEY_MODE_MD5, KEY_MODE_SHA1, KEY_MODE_SHA256, KEY_MODE_SHA512, KEY_MODE_BLAKE2B,
                  KEY_MODE_BLAKE3, KEY_MODE_XXH3_128)
KEY_MODES = (KEY_MODE_FILENAME, KEY_MODE_FILENAME_EXT, KEY_MODE_FULL_PATH) + HASH_KEY_MODES
HASH_ALGORITHM_NAMES = {KEY_MODE_CRC32: "CRC-32", KEY_MODE_MD5: "MD5", KEY_MODE_SHA1: "SHA-1",
                        KEY_MODE_SHA256: "SHA-256", KEY_MODE_SHA512: "SHA-512", KEY_MODE_BLAKE2B: "BLAKE2b",
                        KEY_MODE_BLAKE3: "BLAKE3", KEY_MODE_XXH3_128: "XXH3-128"}
KEY_MODE_LABELS = {
    KEY_MODE_FILENAME: "File name without extension",
    KEY_MODE_FILENAME_EXT: "File name with extension",
    KEY_MODE_FULL_PATH: "Full file path",
    KEY_MODE_CRC32: "File content hash: CRC-32",
    KEY_MODE_MD5: "File content hash: MD5",
    KEY_MODE_SHA1: "File content hash: SHA-1",
    KEY_MODE_SHA256: "File content hash: SHA-256",
    KEY_MODE_SHA512: "File content hash: SHA-512",
    KEY_MODE_BLAKE2B: "File content hash: BLAKE2b",
    KEY_MODE_BLAKE3: "File content hash: BLAKE3 (default, very fast)",
    KEY_MODE_XXH3_128: "File content hash: XXH3-128 (fastest, non-cryptographic)",
}


def _new_hasher(algorithm: str):
    """Incremental hasher with update()/hexdigest() for every content-hash key mode except CRC-32."""
    if algorithm in (KEY_MODE_MD5, KEY_MODE_SHA1, KEY_MODE_SHA256, KEY_MODE_SHA512, KEY_MODE_BLAKE2B):
        return hashlib.new(algorithm)  # BLAKE2b: 64-byte digest (hashlib default).
    if algorithm == KEY_MODE_BLAKE3:
        from blake3 import blake3
        return blake3()
    if algorithm == KEY_MODE_XXH3_128:
        import xxhash
        return xxhash.xxh3_128()
    raise ValueError(f"Unsupported hash algorithm: {algorithm!r}")

DB_COLLISION_SKIP = "skip"
DB_COLLISION_DISAMBIGUATE = "disambiguate_size"
DB_COLLISION_POLICIES = (DB_COLLISION_SKIP, DB_COLLISION_DISAMBIGUATE)

# Ordinal indicators classified as Unicode letters ('Lo') that must be stripped.
EXCLUDED_ORDINAL_CHARS = frozenset({"º", "ª"})  # 'º', 'ª'

# Unicode dash characters normalized to the standard ASCII hyphen '-'.
UNICODE_DASHES_TABLE = str.maketrans({
    "‐": "-",  # Hyphen
    "‑": "-",  # Non-breaking hyphen
    "‒": "-",  # Figure dash
    "–": "-",  # En dash
    "—": "-",  # Em dash
    "―": "-",  # Horizontal bar
    "−": "-",  # Minus sign
    "﹘": "-",  # Small em dash
    "﹣": "-",  # Small hyphen-minus
    "－": "-",  # Fullwidth hyphen-minus
})

HASH_CHUNK_SIZE = 1024 * 1024


def normalize_track_name(raw_stem: str) -> str:
    """
    Normalizes a filename stem for resilient matching:
    NFC, lowercase, Unicode dashes -> '-', and keeps ONLY letters (excluding 'º'/'ª'), digits and '-'.
    Example: 'Ar tis ta & Co. – "Título" (Live) [2025] #1!' -> 'artistaco-títulolive20251'
    """
    normalized = unicodedata.normalize("NFC", raw_stem).lower().translate(UNICODE_DASHES_TABLE)
    cleaned = "".join(
        ch for ch in normalized
        if ch == "-" or ch.isdecimal() or (ch.isalpha() and ch not in EXCLUDED_ORDINAL_CHARS)
    )
    return cleaned if cleaned else normalized.strip()


def get_cache_key(file_path: Path) -> str:
    """Key of the 'File name without extension' mode: the normalized file name."""
    return normalize_track_name(Path(file_path).stem)


def hash_file(path: Path, algorithm: str, chunk_size: int = HASH_CHUNK_SIZE,
              should_continue: Callable[[], bool] | None = None) -> str:
    """
    Returns the lowercase hexadecimal content hash of a file. CRC-32 is the standard IEEE 802.3 checksum
    (zlib; the same value as Windows' RtlComputeCrc32, 7-Zip or WinRAR), as 8 hexadecimal digits.
    """
    if algorithm == KEY_MODE_CRC32:
        crc = 0
        with open(path, "rb") as f:
            while chunk := f.read(chunk_size):
                crc = zlib.crc32(chunk, crc)
                if should_continue is not None and not should_continue():
                    raise InterruptedError("Hashing cancelled.")
        return f"{crc & 0xFFFFFFFF:08x}"
    digest = _new_hasher(algorithm)
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
            if should_continue is not None and not should_continue():
                raise InterruptedError("Hashing cancelled.")
    return digest.hexdigest()


def path_key(path: Path) -> str:
    """Case-insensitive, Unicode-normalized absolute path key with forward slashes."""
    absolute = os.path.abspath(to_standard_path(str(path)))  # Same key with or without the '\\?\' prefix.
    return unicodedata.normalize("NFC", absolute).replace("\\", "/").casefold()


def make_key_function(mode: str, hasher: Callable[[Path], str] | None = None) -> Callable[[Path], str]:
    """Returns the function that computes a file's base key for the given key mode."""
    if mode == KEY_MODE_FILENAME:
        return get_cache_key
    if mode == KEY_MODE_FILENAME_EXT:
        return lambda p: f"{normalize_track_name(Path(p).stem)}{Path(p).suffix.lower()}"
    if mode == KEY_MODE_FULL_PATH:
        return path_key
    if mode in HASH_KEY_MODES:
        if hasher is not None:
            return hasher
        return lambda p: hash_file(Path(p), mode)
    raise ValueError(f"Unknown database key mode: {mode!r}. Allowed: {', '.join(KEY_MODES)}.")


@dataclass
class KeyResolution:
    """Result of resolving effective database keys for a scanned file list."""
    entries: list[tuple[Path, str]] = field(default_factory=list)
    collision_groups: dict[str, list[Path]] = field(default_factory=dict)
    skipped: list[Path] = field(default_factory=list)

    @property
    def colliding_file_count(self) -> int:
        return sum(len(v) for v in self.collision_groups.values())


def _default_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def resolve_audio_cache_keys(
    audio_files: list[Path],
    policy: str = DB_COLLISION_DISAMBIGUATE,
    size_getter: Callable[[Path], int] | None = None,
    key_function: Callable[[Path], str] | None = None,
    shared_keys: bool = False,
) -> KeyResolution:
    """
    Resolves effective database keys while preventing silent overwrites.
    - shared_keys (content-hash key modes): files with the same key ARE the same audio, so they all keep the
      same key and share one fingerprint (analyzed once, every copy grouped). There are no collisions, and
      adding or removing a copy never changes the key of the others.
    - Non-colliding files ALWAYS use their plain base key.
    - Colliding files (same base key) follow the policy:
      * 'skip': keeps the first file and skips the remaining colliding files.
      * 'disambiguate_size': appends '#<bytes>' ONLY to colliding files; if two colliding
        files also share the same byte size, the later duplicate is skipped.
    """
    policy = (policy or "").strip().lower()
    if policy not in DB_COLLISION_POLICIES:
        raise ValueError(
            f"Invalid key collision policy: {policy!r}. Allowed values: {', '.join(DB_COLLISION_POLICIES)}."
        )
    size_of = size_getter or _default_size
    key_of = key_function or get_cache_key

    keyed = [(fp, key_of(fp)) for fp in audio_files]
    if shared_keys:
        return KeyResolution(entries=keyed)
    grouped: dict[str, list[Path]] = {}
    for fp, key in keyed:
        grouped.setdefault(key, []).append(fp)
    collision_groups = {k: paths for k, paths in grouped.items() if len(paths) > 1}

    result = KeyResolution(collision_groups=collision_groups)
    used_keys: set[str] = set()
    for fp, base_key in keyed:
        if base_key not in collision_groups:
            result.entries.append((fp, base_key))
            used_keys.add(base_key)
            continue
        effective = base_key if policy == DB_COLLISION_SKIP else f"{base_key}#{size_of(fp)}"
        if effective in used_keys:
            result.skipped.append(fp)
        else:
            result.entries.append((fp, effective))
            used_keys.add(effective)
    return result
