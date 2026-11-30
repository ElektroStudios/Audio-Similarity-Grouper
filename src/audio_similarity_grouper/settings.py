"""Persistent user settings (JSON next to the application) and shared constants."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from .naming import DB_COLLISION_DISAMBIGUATE, DB_COLLISION_POLICIES, DEFAULT_KEY_MODE, KEY_MODES
from .paths import looks_like_path, resolve_user_path

SETTINGS_FILE_NAME = "audio_similarity_grouper.settings.json"
DEFAULT_CACHE_DB_NAME = "yamnet_embeddings_cache.db"
DEFAULT_YAMNET_MODEL_ID = "google/yamnet/tensorFlow2/yamnet"
TARGET_SAMPLE_RATE = 16000
EMBEDDING_POOLING = "mean_float32"
EMBEDDING_DIMENSIONS = 1024

# Extensions decoded natively by libsndfile (bundled with 'soundfile'): no FFmpeg needed.
NATIVE_EXTENSIONS = (".mp3", ".flac", ".wav", ".ogg", ".oga", ".opus", ".aiff", ".aif", ".caf", ".w64", ".au")
# Extensions decoded through FFmpeg (requires a working FFmpeg executable).
FFMPEG_EXTENSIONS = (".m4a", ".aac", ".wma", ".ape", ".wv", ".mpc", ".tta", ".ac3", ".mp2", ".mka", ".m4b")
STANDARD_EXTENSIONS = NATIVE_EXTENSIONS + FFMPEG_EXTENSIONS
DEFAULT_DISABLED_EXTENSIONS = (".m4b",)  # Audiobooks: not music, off by default.
DEFAULT_ENABLED_EXTENSIONS = tuple(e for e in STANDARD_EXTENSIONS if e not in DEFAULT_DISABLED_EXTENSIONS)
EXTENSION_DESCRIPTIONS = {
    ".mp3": "MPEG-1/2 Audio Layer III", ".flac": "Free Lossless Audio Codec", ".wav": "Waveform Audio (WAV)",
    ".ogg": "Ogg Vorbis", ".oga": "Ogg audio", ".opus": "Ogg Opus", ".aiff": "Audio Interchange File Format",
    ".aif": "Audio Interchange File Format", ".caf": "Apple Core Audio Format", ".w64": "Sony Wave64",
    ".au": "Sun/NeXT audio", ".m4a": "MPEG-4 audio (AAC or ALAC)", ".aac": "Raw AAC (ADTS)",
    ".wma": "Windows Media Audio", ".ape": "Monkey's Audio", ".wv": "WavPack", ".mpc": "Musepack",
    ".tta": "True Audio", ".ac3": "Dolby Digital (AC-3)", ".mp2": "MPEG-1 Audio Layer II",
    ".mka": "Matroska audio", ".m4b": "MPEG-4 audiobook",
}

THEMES = ("System", "Dark", "Light")
CLUSTER_MODES = ("fixed", "auto")
OUTPUT_MODES = ("copy", "move", "m3u8", "preview")
OUTPUT_MODE_LABELS = {
    "copy": "Copy files into cluster folders",
    "move": "Move files into cluster folders",
    "m3u8": "Export M3U8 playlists only",
    "preview": "Preview only (Dry-Run, nothing is written to disk)",
}
WHEN_FINISHED = ("nothing", "sound", "open_output", "sleep", "shutdown")
WHEN_FINISHED_LABELS = {
    "nothing": "Do nothing",
    "sound": "Play a notification sound",
    "open_output": "Open the output folder",
    "sleep": "Put the computer to sleep",
    "shutdown": "Shut down the computer",
}
NORMALIZATION_METHODS = ("standard", "l2")
NORMALIZATION_LABELS = {
    "standard": "StandardScaler (Z-Score)",
    "l2": "L2 Normalizer (Cosine Similarity)",
}
AUTOK_ENGINES = ("minibatch", "full")
AUTOK_ENGINE_LABELS = {
    "minibatch": "Mini-Batch K-Means (faster, approximate)",
    "full": "Full K-Means (slower, more reliable ranking)",
}
INFERENCE_ENGINES = ("auto", "onnx", "tensorflow")
INFERENCE_ENGINE_LABELS = {
    "auto": "Automatic (ONNX Runtime if available, otherwise TensorFlow)",
    "onnx": "ONNX Runtime (lighter and faster)",
    "tensorflow": "TensorFlow",
}
OUTPUT_COLLISION_RENAME = "rename"
OUTPUT_COLLISION_SKIP = "skip"
OUTPUT_COLLISION_OVERWRITE = "overwrite"
OUTPUT_COLLISION_POLICIES = (OUTPUT_COLLISION_RENAME, OUTPUT_COLLISION_SKIP, OUTPUT_COLLISION_OVERWRITE)
OUTPUT_COLLISION_LABELS = {
    "rename": "Create a renamed folder: 'Clusters_KXX (1)', '(2)'...",
    "skip": "Reuse the folder and skip existing files",
    "overwrite": "Reuse the folder and overwrite existing files",
}
DB_COLLISION_LABELS = {
    "disambiguate_size": "Add the file size to colliding keys (key#bytes)",
    "skip": "Skip colliding duplicates (keep the first file only)",
}


def app_base_dir() -> Path:
    """Directory where the application lives: next to the .exe when frozen, the project root otherwise
    (the folder that contains 'src', 'assets' and 'tests')."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def default_settings_path() -> Path:
    return app_base_dir() / SETTINGS_FILE_NAME


def default_cache_db_path() -> Path:
    return app_base_dir() / DEFAULT_CACHE_DB_NAME


# Characters Windows does not allow in file and folder names (plus the control characters 0-31).
INVALID_FOLDER_NAME_CHARS = '<>:"/\\|?*'


def is_invalid_folder_name_char(ch: str) -> bool:
    return ch in INVALID_FOLDER_NAME_CHARS or ord(ch) < 32


def has_invalid_folder_name_chars(text: str) -> bool:
    return any(is_invalid_folder_name_char(ch) for ch in text)


def strip_invalid_folder_name_chars(text: str) -> str:
    """Removes the characters that are not allowed in Windows file and folder names."""
    return "".join(ch for ch in text if not is_invalid_folder_name_char(ch))


def normalize_extension(raw: str) -> str:
    """Normalizes a user-entered extension to '.ext' lowercase form; raises ValueError if invalid."""
    ext = (raw or "").strip().lower()
    if not ext:
        raise ValueError("The extension cannot be empty.")
    if not ext.startswith("."):
        ext = "." + ext
    body = ext[1:]
    if not body or not all(ch.isalnum() for ch in body):
        raise ValueError(f"Invalid extension: {raw!r}.\nUse letters and digits only (for example '.ape').")
    return ext


def parse_excluded_folders(raw: str) -> list[str]:
    """Parses a comma-separated list of folder names into a clean, de-duplicated list."""
    seen: set[str] = set()
    result: list[str] = []
    for part in (raw or "").split(","):
        name = part.strip()
        if name and name.lower() not in seen:
            seen.add(name.lower())
            result.append(name)
    return result


@dataclass
class AppSettings:
    # --- Window / view ---
    theme: str = "System"
    window_geometry: str = ""
    window_state: str = ""
    splitter_state: str = ""
    results_splitter_state: str = ""
    auto_scroll: bool = True
    show_log: bool = True
    show_tray_icon: bool = True
    minimize_to_tray: bool = False
    autok_table_filter: str = "all"
    # --- Paths ---
    input_dir: str = ""
    output_dir: str = ""
    recent_input_dirs: list[str] = field(default_factory=list)
    cache_db_path: str = ""
    ffmpeg_path: str = ""
    backup_folder: str = ""
    # --- File types ---
    enabled_extensions: list[str] = field(default_factory=lambda: list(DEFAULT_ENABLED_EXTENSIONS))
    custom_extensions: list[str] = field(default_factory=list)
    recursive_scan: bool = True
    excluded_folders: str = ""
    # --- Main tab ---
    cluster_mode: str = "fixed"
    fixed_k: int = 10
    auto_unattended: bool = False
    output_mode: str = "copy"
    when_finished: str = "nothing"
    # --- Clustering / Auto-K ---
    normalization: str = "standard"
    autok_engine: str = "minibatch"
    autok_batch_size: int = 1024
    autok_n_init: int = 10
    autok_min: int = 10
    autok_max: int = 20
    autok_step: int = 1
    autok_sample_size: int = 5000
    # --- Database backups ---
    backup_enabled: bool = True
    backup_interval_minutes: int = 60
    backup_every_tracks: int = 1000
    backup_before_destructive: bool = True
    backup_max_keep: int = 2
    # --- Database / output policies ---
    cache_key_mode: str = DEFAULT_KEY_MODE
    db_collision_policy: str = DB_COLLISION_DISAMBIGUATE
    commit_batch_size: int = 100
    output_collision_policy: str = OUTPUT_COLLISION_RENAME
    cluster_prefix: str = "Cluster_"
    # --- Audio analysis (changing these requires resetting the database) ---
    model_id: str = DEFAULT_YAMNET_MODEL_ID
    inference_engine: str = "auto"
    sample_duration_sec: int = 180
    trim_silence_top_db: int = 40
    enable_rms_normalization: bool = True
    # --- Performance / system ---
    decode_workers: int = 2
    reserve_inference_memory: bool = True  # ONNX Runtime memory arena: ~15% faster, ~300 MB more memory.
    prevent_sleep: bool = True
    confirm_exit_idle: bool = False

    # ------------------------------------------------------------------
    @property
    def active_extensions(self) -> set[str]:
        """Union of the enabled standard extensions and custom extensions."""
        return {e.lower() for e in self.enabled_extensions} | {e.lower() for e in self.custom_extensions}

    def resolved(self, base_dir: Path | None = None) -> "AppSettings":
        """
        Copy with every folder and file path made absolute: relative paths ('.\\..\\cache.db', 'Music') are
        resolved against the application folder and environment variables are expanded. The settings file keeps
        what the user typed; tasks and file operations always work with the resolved copy.
        """
        base = base_dir or app_base_dir()
        ffmpeg = self.ffmpeg_path.strip()
        return replace(
            self,
            input_dir=resolve_user_path(self.input_dir, base),
            output_dir=resolve_user_path(self.output_dir, base),
            cache_db_path=resolve_user_path(self.cache_db_path, base),
            backup_folder=resolve_user_path(self.backup_folder, base),
            ffmpeg_path=resolve_user_path(ffmpeg, base) if ffmpeg and looks_like_path(ffmpeg) else ffmpeg,
        )

    @property
    def effective_cache_db_path(self) -> Path:
        """Database file; relative paths and environment variables are resolved against the application folder."""
        if self.cache_db_path.strip():
            return Path(resolve_user_path(self.cache_db_path, app_base_dir()))
        return default_cache_db_path()

    @property
    def effective_cache_config_path(self) -> Path:
        return self.effective_cache_db_path.with_suffix(".config.json")

    @property
    def effective_backup_folder(self) -> Path:
        if self.backup_folder.strip():
            return Path(resolve_user_path(self.backup_folder, app_base_dir()))
        return self.effective_cache_db_path.parent / "backups"

    def add_recent_input_dir(self, path: str, limit: int = 10) -> None:
        if not path:
            return
        norm = str(Path(path))
        items = [p for p in self.recent_input_dirs if Path(p) != Path(norm)]
        self.recent_input_dirs = ([norm] + items)[:limit]

    def autok_candidates_preview(self) -> list[int]:
        """Folder counts that Auto-K will evaluate (before clamping to the number of analyzed files)."""
        if self.autok_step < 1 or self.autok_max < self.autok_min:
            return []
        values = list(range(self.autok_min, self.autok_max + 1, self.autok_step))
        if values and values[-1] != self.autok_max:
            values.append(self.autok_max)
        return values

    # ------------------------------------------------------------------
    def validate(self) -> list[str]:
        """Returns a list of human-readable validation errors (empty when valid)."""
        errors: list[str] = []
        if not self.active_extensions:
            errors.append("At least one audio file extension must be enabled.")
        if self.fixed_k < 2:
            errors.append("The fixed number of folders must be at least 2.")
        if self.autok_min < 2:
            errors.append("The Auto-K minimum number of folders must be at least 2.")
        if self.autok_max < self.autok_min:
            errors.append("The Auto-K maximum must be greater than or equal to the minimum.")
        if self.autok_step < 1:
            errors.append("The Auto-K step must be at least 1.")
        if self.autok_batch_size < 1:
            errors.append("The Auto-K batch size must be a positive number.")
        if self.autok_n_init < 1:
            errors.append("The number of K-Means initializations must be a positive number.")
        if self.autok_sample_size < 0:
            errors.append("The Silhouette sample size must be 0 (exact) or a positive number.")
        if self.sample_duration_sec < 0:
            errors.append("The sample duration must be 0 (whole file) or a positive number of seconds.")
        if self.trim_silence_top_db < 0:
            errors.append("The silence trim threshold must be 0 (disabled) or a positive number of decibels.")
        if self.decode_workers < 1:
            errors.append("The number of decode workers must be at least 1.")
        if self.commit_batch_size < 1:
            errors.append("The commit batch size must be at least 1.")
        if self.backup_max_keep < 1:
            errors.append("The maximum number of backups to keep must be at least 1.")
        if self.cache_key_mode not in KEY_MODES:
            errors.append(f"Invalid database key mode: {self.cache_key_mode!r}.")
        if self.db_collision_policy not in DB_COLLISION_POLICIES:
            errors.append(f"Invalid key collision policy: {self.db_collision_policy!r}.")
        if self.output_collision_policy not in OUTPUT_COLLISION_POLICIES:
            errors.append(f"Invalid output folder collision policy: {self.output_collision_policy!r}.")
        if self.inference_engine not in INFERENCE_ENGINES:
            errors.append(f"Invalid inference engine: {self.inference_engine!r}.")
        if not self.cluster_prefix.strip():
            errors.append("The cluster folder prefix cannot be empty.")
        elif has_invalid_folder_name_chars(self.cluster_prefix):
            errors.append("The cluster folder prefix contains characters that are not allowed in folder names.")
        if not self.model_id.strip():
            errors.append("The YAMNet model ID cannot be empty.")
        return errors

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AppSettings":
        """Builds settings from a (possibly partial or outdated) dict, coercing types and ignoring unknown keys."""
        defaults = cls()
        kwargs = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            default_value = getattr(defaults, f.name)
            raw = data[f.name]
            try:
                if isinstance(default_value, bool):
                    value = bool(raw)
                elif isinstance(default_value, int):
                    value = int(raw)
                elif isinstance(default_value, list):
                    value = [str(x) for x in raw] if isinstance(raw, list) else default_value
                else:
                    value = str(raw)
            except (TypeError, ValueError):
                value = default_value
            kwargs[f.name] = value
        obj = cls(**kwargs)
        # Clamp enumerations to known values so a hand-edited file cannot break the UI.
        for name, allowed, fallback in (
            ("theme", THEMES, "System"), ("cluster_mode", CLUSTER_MODES, "fixed"),
            ("output_mode", OUTPUT_MODES, "copy"), ("when_finished", WHEN_FINISHED, "nothing"),
            ("normalization", NORMALIZATION_METHODS, "standard"), ("autok_engine", AUTOK_ENGINES, "minibatch"),
            ("db_collision_policy", DB_COLLISION_POLICIES, DB_COLLISION_DISAMBIGUATE),
            ("output_collision_policy", OUTPUT_COLLISION_POLICIES, OUTPUT_COLLISION_RENAME),
            ("autok_table_filter", ("all", "top10"), "all"), ("cache_key_mode", KEY_MODES, DEFAULT_KEY_MODE),
            ("inference_engine", INFERENCE_ENGINES, "auto"),
        ):
            if getattr(obj, name) not in allowed:
                setattr(obj, name, fallback)
        # '.alac' was never a real file extension (ALAC lives inside .m4a/.caf): drop it from old settings.
        obj.enabled_extensions = [e for e in obj.enabled_extensions if e.lower() != ".alac"]
        obj.custom_extensions = [e for e in obj.custom_extensions if e.lower() != ".alac"]
        return obj


def load_settings(path: Path | None = None) -> AppSettings:
    """Loads settings from JSON; returns defaults if missing or unreadable."""
    path = Path(path) if path else default_settings_path()
    if not path.is_file():
        return AppSettings()
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return AppSettings()
        return AppSettings.from_dict(data)
    except (OSError, ValueError):
        return AppSettings()


def save_settings(settings: AppSettings, path: Path | None = None) -> Path:
    """Saves settings atomically as pretty-printed JSON."""
    path = Path(path) if path else default_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(settings.to_dict(), f, indent=4, ensure_ascii=False)
        f.write("\n")
    tmp.replace(path)
    return path
