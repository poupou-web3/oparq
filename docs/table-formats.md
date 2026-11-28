# Delta Lake and Iceberg tables

A Delta Lake, Apache Iceberg or Apache Hudi table lists its current data
files in its own metadata. Its directory can also hold files the table has
already removed (until `VACUUM` or orphan-file cleanup), and the table
records each file's size and statistics. So oparq treats tables differently
from plain Parquet:

- `fit_dataset` learns a plan from the files of the table's current snapshot,
  found through the table's own library.
- The plan is applied by the table's own maintenance, which rewrites files and
  commits the swap atomically: Iceberg's `rewrite_data_files`, Delta's
  `OPTIMIZE`, or `oparq.tables.rewrite_delta`, which commits through delta-rs.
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

**With PyIceberg only.** `tables.apply_iceberg_sort_order(table, plan)` sets the
table's sort order (a metadata commit), which Spark, Flink and the procedure
above then use. PyIceberg 0.12 cannot run `rewrite_data_files` itself, and it
does not sort when it writes. For tables small enough to sort one partition in
memory, the [example](../examples/table_maintenance.py) reads each partition,
sorts it with `tables.sort_rows(rows, plan)` and calls `table.overwrite`. That
commit fails if the table changed meanwhile, but it is recorded as a data
change (delete and append), unlike the procedure.

## Apply it to a Delta table

**Sort by the whole plan: `tables.rewrite_delta`.**

```python
from oparq import tables

result = tables.rewrite_delta("s3://bucket/events", plan, target_file_size="512MiB",
                              storage_options={"AWS_REGION": "eu-west-1"})
print(result.bytes_before, result.bytes_after, result.version)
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
(`force=True` rewrites them). `partitions=[{"day": "2026-11-01"}]` selects
partitions by their logged values. Each partition is sorted in memory. Tables
with deletion vectors, column mapping, row tracking or Iceberg compatibility
(UniForm) are refused, because their files carry information a plain rewrite
would lose; use Z-order for those. Replaced files stay on storage for time
travel until `VACUUM`. `rewrite_delta` needs `deltalake` 1.6.4 or later.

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
