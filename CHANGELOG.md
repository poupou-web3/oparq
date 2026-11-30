# Changelog

## 0.4.0 — 2026-11-30

- `oparq rewrite-table` CLI command for native Delta Lake and Iceberg sorted rewrites (plus `--sort-order-only` for Iceberg sort-order metadata commits), exposing `--target-file-size`, `--max-file-size`, `--sort-backend`, `--workers`, `--memory-budget`, `--partitions`, `--allow-growth`, `--dry-run`, `--progress`, `--shard`, and `--on-delete-files`.
- Native Iceberg sorted rewrites (`oparq.tables.rewrite_iceberg`): sorts each partition (streaming via `_RollingWriter` with Arrow or spilling via `sort_backend="duckdb"`), enforces `max_file_size`, rebuilds source page indexes and bloom filters across column renames, preserves `PARQUET:field_id` and Iceberg column statistics, supports partition-evolved specs and partition-scoped manifest commit validation, handles active delete files (`on_delete_files="skip" | "apply" | "error"`), supports `workers=0` / `memory_budget` / `allow_growth` / `dry_run` / `progress` / `shard`, and commits atomic Iceberg `replace` snapshots via PyIceberg with optimistic concurrency retries.
- `rewrite_delta` now streams DuckDB and Arrow partitions through `_RollingWriter` with `max_file_size` caps and rebuilt page indexes/bloom filters, supports `sort_backend="duckdb"` spilling (`memory_limit`, `temp_directory`, `duckdb_threads`), `workers=0` and `memory_budget` parallel partition rewrites with serialized commits, non-growth guards (`allow_growth=False`), `dry_run`, `progress`, `shard`, and Delta tables with `columnMapping` (`name` and `id` modes).
- Apache Hudi support: `from_hudi`, `fit_dataset` and `oparq fit` read `.hoodie/` timelines directly (including binary Avro `.rollback` files with zero-dependency `null`/`deflate` OCF decoding, failing loudly on corrupt or unsupported `.rollback`/`.replacecommit` instants, and ignoring replaced file groups, orphan files, and `_hoodie_*` metadata columns), and `hudi_clustering_sql` / `hudi_clustering_options` / `table_commands` emit Hudi clustering commands.
- Added Moto S3-emulated Delta/Iceberg/Parquet CI tests, local HTTP Iceberg REST catalog integration tests, opt-in live S3/GCS/REST catalog tests (`tests/test_tables_cloud.py`, `.github/workflows/cloud-integration.yml`), and `ruff` + `mypy` CI gates.
- Delta Lake and Iceberg tables: `fit_dataset` accepts a table root or a directory inside it, a `deltalake.DeltaTable`, or a PyIceberg table, and samples only the files of the current snapshot, with the table's current column names; `RewritePlan.table` records the table and snapshot. `oparq fit` gains `--iceberg-catalog`, `--catalog-property`, `--storage-option`, `--spark-table` and `--table-target-file-size`, and prints ready-to-run maintenance for the table.
- `oparq.tables` applies a plan with a table's own tools: `rewrite_delta` sorts each Delta partition and commits the swap through delta-rs as `dataChange=false` after checking that the files read are still live; `iceberg_rewrite_sql` / `iceberg_write_order_sql` build Spark's `rewrite_data_files` sort procedure and write order; `apply_iceberg_sort_order`, `delta_optimize_sql`, `zorder_columns`, `sort_rows` and `table_commands`. New extras: `oparq[delta]`, `oparq[iceberg]`. See `docs/table-formats.md` and `examples/table_maintenance.py`.
- `read_parquet`, `rewrite`, `rewrite_dataset` and the CLI refuse files of a Delta Lake, Iceberg or Hudi table at, above or below the source or destination (`TableFormatError`), since the table's metadata decides which files are live; `ignore_table_metadata=True` / `--ignore-table-metadata` overrides.
- Compact partitions: `rewrite_dataset(..., scope="partition", target_file_size="512MB")` / `--scope partition` sorts all files of each leaf directory together and writes them as fewer files of about the target size, capped by `max_file_size` / `--max-file-size` (default 1.25 × the target), into a new tree, with per-partition guards, checkpoints, shards and workers. Results are in `DatasetRewriteResult.partitions` (`PartitionResult`).
- Rewrite dataset files concurrently: `workers=` / `--workers` runs files on a thread pool within a `memory_budget` that learns decoded bytes per row and checks live Arrow allocations. Outputs are byte-identical to serial runs.
- Split a dataset across machines without overlap with `shard="i/N"` / `--shard`, using a stable hash of each relative path.
- Resume interrupted rewrites from per-file checkpoint markers in `<destination>/_oparq/checkpoint` (on by default; `checkpoint=False` / `--no-checkpoint`). A marker is honored only when the source, plan keys, writer settings and output still match; leftover hidden temporaries are removed.
- Prefetch remote source files ahead of the workers that decode them (`prefetch=`), fetching larger files as concurrent ranged reads.
- Read Parquet footers concurrently in dataset preflight, `fit_dataset`, `inspect_compression`, directory reads and consolidation; preflight lists the destination once instead of checking each output path, and rewrites reuse footers instead of reading them again.
- `fit_dataset` inspects 256 spread footers plus the training files by default (`footer_files=None` for all) and samples 32 files instead of 8.
- `fit_dataset` and `sample_dataset` take windows starting at a seeded random row group (`sample_method="row_groups"`) instead of only each file's first rows; `"head"` keeps the previous behavior. Plans fitted with defaults may therefore differ from 0.3.0.
- `fit_dataset` checks the plan on held-out files and stores per-file results in `RewritePlan.validation`; `oparq fit` prints a summary.
- `rewrite_dataset` adds `progress`, `io_threads`, `DatasetRewriteResult.resumed_files`, `removed_temporaries`, `shard`, and `WriteResult.resumed`.

## 0.3.0 — 2026-10-02

- Learn and serialize a fixed row-order plan, then apply it without repeating planning.
- Preserve file-tree paths and partition directories when rewriting local, S3, and GCS datasets.
- Preserve source codecs and known encoder levels; reject guesses about unknown source levels.
- Retain original bytes for no-sort plans and reject non-improving storage-only rewrites.
- Support mandatory leading keys while discovering compression-friendly suffix keys.
- Add an optional DuckDB external-sort backend; retain Arrow as the default.
- Separate native planning, permutation, gathering, and writing timings.
- Remove algorithm aliases; accept only documented canonical strategy names.
- Reject malformed Arrow strings at the DuckDB import boundary to prevent byte loss.
- Validate full-row compression results for 21 datasets and exact engine outputs for three datasets.
- Add distribution checks, documentation, and benchmark-results publication tools.
- Reject differing file schemas and unrecoverable Hive partition values instead of silently dropping columns when reading or consolidating a directory.
- Skip `.`- and `_`-prefixed paths during inventory, and give temporary and candidate outputs hidden names so interrupted rewrites cannot add readable data files.
- Create local outputs with the process umask rather than owner-only permissions.
- Leave tables with columns Arrow cannot reorder (such as `string_view`) unsearched and unsorted instead of failing; a required prefix on them is an error.
- Reject DuckDB-incompatible types (intervals, float16, decimal256, null, list views) during preflight instead of mid-rewrite.
- Skip the `runs` search when no key can be selected; report CLI user errors without tracebacks.
- Add the `all` algorithm, which compares every planner's proposal, and `full=True` / `--full` planning on every row.
- Rebuild a source page index and bloom filters when rewriting files.
- Let `oparq plan` and `oparq benchmark` compare orders when the source level is unknown, using one stated codec setting for every order.
- Support PyArrow 16+ (18+ on Python 3.13); CI also tests the oldest supported releases.

This is an early release. Cloud access is covered by injected filesystem tests,
not an integration run against a production account. Heuristic sort selection
does not promise the smallest possible file.
