# Fingerprint database

Module: `src/audio_similarity_grouper/cache_db.py`. Default files, next to the application:
`yamnet_embeddings_cache.db` (SQLite, WAL mode) and `yamnet_embeddings_cache.config.json`.

## Schema

```sql
CREATE TABLE embeddings (
    file_name TEXT PRIMARY KEY,          -- the file identification key (see "Keys")
    sample_duration INTEGER NOT NULL,
    trim_silence_top_db INTEGER NOT NULL,
    enable_rms_normalization INTEGER NOT NULL,
    embedding BLOB NOT NULL               -- 1,024 float32 values, mean-pooled YAMNet embedding
);
CREATE TABLE file_hashes (path, algorithm, size, mtime_ns, digest, PRIMARY KEY (path, algorithm));
```

Every row stores the analysis settings it was made with (`AudioParams.row_signature`). The config JSON stores
the full `AudioParams.consistency_config()` (model id, duration, trim, RMS flag, key mode, pooling, sample rate)
under a `_WARNING_DO_NOT_EDIT` header (`CONFIG_WARNING_HEADER`), written with CRLF line endings.

## Schema versions

The schema version lives in `PRAGMA user_version`. Version 1 is the first published schema.

- `open_cache_db` creates new databases with `user_version = SCHEMA_VERSION`.
- `upgrade_db_schema_if_needed(db_path, log, before_upgrade)` runs first in `evaluate_cache_consistency`:
  - a file whose `embeddings` table has other columns -> `DatabaseSchemaError` ("not a database of this
    application"); the GUI shows it in a "Database Error" dialog and nothing is touched;
  - `user_version` greater than `SCHEMA_VERSION` -> `DatabaseSchemaError` ("created by a newer version");
  - `user_version` 0 (databases made before versions were recorded) -> stamped as 1 without other changes;
  - lower versions -> `before_upgrade()` (the GUI makes a safety backup and aborts if it fails), then each step
    `SCHEMA_UPGRADES[n]` (version n-1 -> n) runs in its own transaction and sets `user_version = n`. A failing
    step rolls back and leaves the previous version.
- `ConsistencyReport.upgrade_steps` tells the GUI how many steps ran (it logs them as `[DATABASE]` warnings).

### How to change the schema

1. Write `def _upgrade_to_2(conn): ...` (plain SQL, idempotent where possible, no commit inside).
2. Register it: `SCHEMA_UPGRADES[2] = _upgrade_to_2`, bump `SCHEMA_VERSION = 2`, update `CREATE_TABLE_SQL`
   / `TARGET_COLUMNS` so new databases are created directly at version 2.
3. `upgrade_db_schema_if_needed` validates columns against `TARGET_COLUMNS` before upgrading: if the step changes
   the `embeddings` columns, validate against the columns of the version being upgraded instead.
4. Add a test that builds a version 1 database (with rows), runs the consistency check and verifies the data and
   `user_version` afterwards, plus a test that a failing step leaves version 1.
5. Mention it in the CHANGELOG.

There is **no** compatibility code for databases this application did not create, and none must be added. The
maintainer explicitly removed the old command-line script's migration: the application is the only producer of
its database format.

## Consistency check

`evaluate_cache_consistency(db, cfg, params, audio_extensions, log, before_upgrade)`:

- no config yet -> config written, OK;
- config matches -> OK; corrupted config -> not OK (reset required);
- any analysis setting differs -> not OK with `diffs` = [(name, old, new)]. **Nothing is deleted**: the GUI
  asks (`confirm_db_reset`) and only then calls `reset_cache` after a safety backup;
- only `cache_key_mode` differs -> the GUI offers to convert keys without analyzing again (`rekey_embeddings`);
- config lost but rows exist -> the distinct row signatures decide: all equal to the current settings ->
  config recreated (`config_recreated=True`), otherwise a mismatch is reported.

## Keys (`naming.py`)

- Modes (stored strings, never rename them): `alnum_and_ascii_dash_only` (file name without extension,
  normalized), `filename_with_extension`, `full_path`, and content hashes `crc32`, `md5`, `sha1`, `sha256`,
  `sha512`, `blake2b`, `blake3`, `xxh3_128`.
- `DEFAULT_KEY_MODE = KEY_MODE_BLAKE3` (label "File content hash: BLAKE3 (default, very fast)").
  Measured on the maintainer's class of hardware: BLAKE3 about 4 GB/s, SHA-256 1.3 GB/s (SHA-NI), XXH3 8.8 GB/s.
- Hashes are the standard algorithms; CRC-32 is IEEE 802.3 (`zlib.crc32`), 8 lowercase hex digits; test
  vectors in `tests/test_naming.py` ("123456789" -> `cbf43926`). BLAKE3 needs the `blake3` package and XXH3
  the `xxhash` package (both in requirements and in the PyInstaller hidden imports).
- Content hash modes use **shared keys**: identical copies get the same key and are analyzed once; adding or
  removing a copy never changes the original's key. Hashes are cached in `file_hashes` by
  (path, algorithm) with size and mtime, so only new or modified files are read again.
- Name-based modes can collide: policy `disambiguate_size` (default) appends `#<size>`, `skip` skips them.
  Never use `#size` disambiguation for hash keys (it caused re-analysis when a copy appeared).

## Other operations

- `DatabaseGuard` keeps an idle connection open so the file cannot be deleted from outside while the app runs;
  release it before reset, restore, delete or schema checks, and acquire it again afterwards.
- Backups: online SQLite backup API into `backups/` with prefix `yamnet_cache_backup_`, rotation by
  `max_keep`; `AutoBackupPolicy` triggers by minutes (default 60) and/or analyzed files; default keep 2.
- `load_embeddings_for_keys(conn, params, keys)` streams rows and keeps only the requested keys: grouping and
  Auto-K only ever use the files of the current input folder, even with a database shared by many folders.
- Progress is committed in batches (`commit_batch_size`) and on cancel ("[DATABASE] Progress saved").
- Maintenance: `integrity_check`, `vacuum_database`, `find_orphan_keys` + `prune_keys`, `get_db_summary`
  (does not create a missing database).
