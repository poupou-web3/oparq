# Delta Lake, Iceberg and Hudi tables

A Delta Lake, Apache Iceberg or Apache Hudi table lists its current data
files in its own metadata. Its directory can also hold files the table has
already removed (until `VACUUM`, orphan-file cleanup or Hudi's cleaner), and
the table records each file's size and statistics. So oparq treats tables
differently from plain Parquet:

- `fit_dataset` learns a plan from the files of the table's current snapshot,
  found through the table's library or metadata (`.hoodie/` timeline for Hudi).
- The plan is applied by the table's own maintenance, which rewrites files and
  commits the swap atomically: `oparq.tables.rewrite_iceberg` or Spark's
  `rewrite_data_files`, `oparq.tables.rewrite_delta` or Delta's `OPTIMIZE`,
  and Hudi's `run_clustering`.
- `rewrite`, `rewrite_dataset` and `read_parquet` refuse a table's files
  (`TableFormatError`). Rewriting them directly would read removed files
  as live rows, and replacing or adding files behind the table's back breaks
  it.

```bash
pip install "oparq[delta]"     # delta-rs
pip install "oparq[iceberg]"   # PyIceberg
```

## Learn a plan from a table

Pass the table's root (a path or URI), a directory inside it such as one
partition, or the table object from its library:

```python
import oparq
from deltalake import DeltaTable
from pyiceberg.catalog import load_catalog

plan = oparq.fit_dataset("s3://bucket/warehouse/events")          # Delta or Iceberg root
plan = oparq.fit_dataset("s3://bucket/warehouse/events/day=2026-11-01")  # one partition
plan = oparq.fit_dataset(DeltaTable("s3://bucket/events", storage_options={"AWS_REGION": "eu-west-1"}))
plan = oparq.fit_dataset(load_catalog("prod").load_table("db.events"))
plan.save("events-plan.json")
print(plan.table)   # format, location, snapshot, files fitted on, partition columns
```

```bash
oparq fit s3://bucket/warehouse/events events-plan.json --storage-option AWS_REGION=eu-west-1
oparq fit db.events events-plan.json --iceberg-catalog prod --spark-table prod.db.events
```

On a table, fitting differs from plain Parquet in these ways:

- Only live files of one snapshot are sampled: the Delta version, or the
  Iceberg snapshot, is recorded in `plan.table`. A directory inside the table
  restricts sampling to the live files below it.
- Columns take the table's current names. Iceberg files are matched by field
  id, so renamed columns are followed; Delta column mapping is resolved. Files
  written before a schema change are unified with the newer ones.
- Identity partition columns are never chosen as keys: they are constant
  within a partition.
- An unknown compression level falls back to the codec default (with a note
  in `plan.table`), since the table's own writer will encode the result. An
  Iceberg `write.parquet.compression-level` property is used when set.
- Remote Delta files are read through delta-rs's own storage (the same
  `storage_options`), and Iceberg files through the table's FileIO (catalog
  credentials). Pass `filesystem=` to use an Arrow filesystem instead.
- An Iceberg table opened from its directory uses its newest metadata file. A
  catalog is authoritative, so prefer `catalog.load_table` where you have one.

`oparq fit` prints the commands below, filled in for the table. Plans that rank
values by frequency (the `frequency` algorithm) cannot be expressed by table
engines; the default algorithms learn natural orders.

## Apply it to an Iceberg table

**With Spark (production scale).** The `rewrite_data_files` procedure sorts
existing files and commits a `replace` snapshot, which readers treat as no
data change. Setting the table's write order makes later Spark writes sorted
too:

```python
from oparq import tables

spark.sql(tables.iceberg_write_order_sql(plan, "prod.db.events"))
spark.sql(tables.iceberg_rewrite_sql(plan, "prod.db.events", target_file_size="512MiB"))
```

```sql
ALTER TABLE prod.db.events WRITE ORDERED BY status ASC NULLS LAST, user_id ASC NULLS LAST;
CALL prod.system.rewrite_data_files(
  table => 'db.events',
  strategy => 'sort',
  sort_order => 'status ASC NULLS LAST, user_id ASC NULLS LAST',
  options => map('rewrite-all', 'true', 'partial-progress.enabled', 'true',
                 'target-file-size-bytes', '536870912')
);
```

`rewrite-all` is needed: by default the procedure only selects files that are
too small or too large, so well-sized unsorted files would stay as they are.
`partial-progress.enabled` commits groups as they finish, so a long rewrite
keeps its progress if it fails. Pass `where="..."` to limit the rewrite to some
partitions. These commands need the Iceberg Spark SQL extensions.

**With Python only (`tables.rewrite_iceberg`).** Without Spark,
`tables.rewrite_iceberg(table, plan)` sorts each partition's live Parquet files
(in memory with Arrow, or spilling to disk with `sort_backend="duckdb"`), writes
new files with `PARQUET:field_id` and Iceberg column statistics, and commits an
atomic Iceberg `replace` snapshot through PyIceberg (which streaming and
incremental readers treat as no data change). Set `workers > 1` to sort and
write partitions in parallel while serializing catalog commits, and
`update_sort_order=True` to also update the table's default sort order:

```python
from oparq import tables

result = tables.rewrite_iceberg(
    table, plan, target_file_size="512MiB",
    sort_backend="duckdb", workers=4, update_sort_order=True,
)
print(result.bytes_before, result.bytes_after, result.snapshot_id)
```

Or from the command line:

```bash
oparq rewrite-table db.events --plan events-plan.json \
  --iceberg-catalog prod --target-file-size 512MiB \
  --sort-backend duckdb --workers 4 --update-sort-order

# Metadata-only default sort order update (apply_iceberg_sort_order):
oparq rewrite-table db.events --plan events-plan.json \
  --iceberg-catalog prod --sort-order-only
```

A rerun skips partitions oparq already wrote with the same keys (`force=True`
rewrites them). By default, a rewritten partition is committed only when its
candidate files are strictly smaller than the files they replace; otherwise
the candidate files are removed and the partition is skipped with
`skip_reason="no_size_reduction"` (pass `allow_growth=True` to commit anyway).
Pass `max_file_size` (default `1.25×` `target_file_size`) to cap output file
sizes, `dry_run=True` to preview affected partitions without writing or
committing, `progress=fn` to receive `(partition_result, completed, total)` as
each partition finishes, `shard="i/N"` (or `(i, N)`) to split partitions
disjointly across workers or machines, `workers=0` (one per CPU) or `workers > 1`
with `memory_budget` (default 70% of RAM) to bound concurrent in-flight memory,
and `sort_backend="duckdb"` to stream sorted batches directly to output files
without buffering a full output file in memory. Source page indexes and bloom
filters are rebuilt automatically. Commit validation and manifest rewrites are
scoped to the rewritten partition's manifests rather than scanning the entire
table. Concurrent appends are preserved; concurrent deletes or compactions of
the same files abort that partition and clean up its newly written files. By default (`on_delete_files="skip"`),
partitions with active position or equality delete files are skipped
(`skip_reason="delete_files"`) while clean partitions are rewritten. Pass
`on_delete_files="apply"` to rewrite partitions with position delete files
through PyIceberg's delete-applying scan (bypassing the non-growth guard so
delete compaction always commits; partitions with equality delete files
are still skipped with `skip_reason="equality_delete_files"`), or
`on_delete_files="error"` to refuse targeted partitions with active delete
files. `tables.apply_iceberg_sort_order(table, plan)` updates the sort order
metadata only.

## Apply it to a Delta table

**Sort by the whole plan: `tables.rewrite_delta`.**

```python
from oparq import tables

result = tables.rewrite_delta("s3://bucket/events", plan, target_file_size="512MiB",
                              storage_options={"AWS_REGION": "eu-west-1"})
print(result.bytes_before, result.bytes_after, result.version)
```

Or from the command line:

```bash
oparq rewrite-table s3://bucket/events --plan events-plan.json \
  --target-file-size 512MiB --storage-option AWS_REGION=eu-west-1 \
  --sort-backend duckdb --workers 4 --partitions day=2026-11-01
```

For each partition, one at a time:

1. The partition's live files are read, sorted by the plan, and written beside
   them as files of about `target_file_size`.
2. delta-rs commits a transaction that removes exactly the files read and adds
   the new ones, marked `dataChange=false` like `OPTIMIZE`. Streaming readers
   and the change data feed ignore it. New files carry exact statistics for
   integer, date, short string and UTC timestamp columns.
3. Before committing, the table is reloaded and every file read must still be
   live. The commit fails rather than apply on top of a newer version, and is
   then retried. A concurrent append to the partition is kept. A concurrent
   delete, update or compaction of the same files aborts that partition and
   removes the files written for it. Partitions already committed stay done.

A rerun skips partitions whose files oparq already wrote with the same keys
(`force=True` rewrites them). By default, a rewritten partition is committed
only when its candidate files are strictly smaller than the files they
replace; otherwise the candidate files are deleted and the partition is
skipped with `skip_reason="no_size_reduction"` (pass `allow_growth=True` to commit
anyway). Pass `dry_run=True` to preview affected partitions without writing or
committing, `progress=fn` to receive `(partition_result, completed, total)` as
each partition finishes, and `shard="i/N"` (or `(i, N)`) to split partitions
disjointly across workers or machines. `partitions=[{"day": "2026-11-01"}]`
selects partitions by their logged values. Pass `max_file_size` (default `1.25×` `target_file_size`) to cap output file
sizes, `sort_backend="duckdb"` (with optional `memory_limit`, `temp_directory`
and `duckdb_threads`) to spill large partitions to disk and stream sorted
batches directly into output files, and `workers=0` (one per CPU) or
`workers > 1` with `memory_budget` (default 70% of RAM) to rewrite partitions
concurrently within a memory bound while serializing log commits. Source page
indexes and bloom filters are rebuilt automatically. Tables
with `columnMapping` (`name` or `id` mode) are supported with physical names
and `PARQUET:field_id` preserved. Tables with deletion vectors, row tracking or
Iceberg compatibility (UniForm) are refused, because delta-rs's
`AddAction`/`RemoveAction` APIs cannot preserve deletion vectors, row IDs, or
synced Iceberg metadata; use Z-order for those. Replaced files stay on storage
for time travel until `VACUUM`. `rewrite_delta` needs `deltalake` 1.6.4 or
later.

**Z-order: `OPTIMIZE ... ZORDER BY`.** Delta's built-in optimizer interleaves
its columns on a Z-order curve instead of sorting, so oparq passes only the
plan's leading key:

```python
from deltalake import DeltaTable

DeltaTable("s3://bucket/events").optimize.z_order(tables.zorder_columns(plan))
spark.sql(tables.delta_optimize_sql(plan, "events"))   # OPTIMIZE events ZORDER BY (status)
```

Measured on two of the benchmark datasets, each loaded as a 6-file Delta
table (delta-rs 1.6.6, ZSTD level 3 for every variant, plan learned by
`fit_dataset` on the table, one 10-core laptop), Z-order recovered part of
the sorted rewrite's saving, and every key added after the first made files
larger:

| Dataset | Plan keys | Input order | Z-order, 1 key | Z-order, 2 keys | Z-order, 3 keys | `rewrite_delta` |
| --- | --- | --- | --- | --- | --- | --- |
| stock (6.0M rows, 7 columns) | high, price, low | 59.5 MB | −11.0% | −3.7% | −0.2% | **−28.1%** (6.7 s) |
| Solana transfers (2.0M rows, 30 columns) | FROM_ACCOUNT, TO_ACCOUNT_DESTINATION | 344.4 MB | −45.9% | −27.6% | — | **−49.2%** (7.3 s) |

Bin-packing alone (`optimize.compact`) changed sizes by −0.1% and +1.3%. On
the Hits files, `fit_dataset` kept input order (they are already clustered),
so there was nothing to apply.

## Apply it to an Apache Hudi table

`fit_dataset` and `oparq fit` read Hudi's `.hoodie/` timeline directly (no
extra dependency needed), sampling only live Parquet base files while ignoring
rolled-back commits (both JSON and Avro OCF `.rollback` instants with `null` or
`deflate` codecs, or any codec when `fastavro` is installed; unreadable
`.rollback` / `.replacecommit` instants raise `ValueError` rather than leaking
stale files), replaced file groups, orphan files, and `_hoodie_*` metadata
columns. Apply the learned plan with Hudi's clustering procedure or
writer configuration:

```python
from oparq import tables

plan = oparq.fit_dataset("s3://bucket/warehouse/events_hudi")
spark.sql(tables.hudi_clustering_sql(plan))
options = tables.hudi_clustering_options(plan)
```

## Full example

[`examples/table_maintenance.py`](../examples/table_maintenance.py) builds a
small Delta table and an Iceberg table (SQLite catalog) and runs every step
above, printing sizes before and after. It also shows how to call the Spark
commands from PySpark. Its step functions take your own table URIs or catalog
tables.

```bash
pip install "oparq[delta,iceberg]" sqlalchemy
python examples/table_maintenance.py
```

## What is detected and refused

A table is detected by `_delta_log/` (Delta Lake), `.hoodie/` (Hudi), or
`metadata/` containing `*.metadata.json` or `version-hint.text` (Iceberg), in
the source directory, in any directory above it, or anywhere below it in the
listing. Checking the directories above costs one batch of metadata requests
per level, once per call. `read_parquet`, `rewrite`, `rewrite_dataset` (source
and destination) and the `plan`, `benchmark` and `rewrite` commands refuse
these files with `TableFormatError`, which names the table root.

`ignore_table_metadata=True` (`--ignore-table-metadata`) treats the files as
plain Parquet. Use it only when the marker is stale, for example a directory
copied without its table. Iceberg tables whose data files live outside the
table location (`write.data.path`) cannot be detected from the data directory.
