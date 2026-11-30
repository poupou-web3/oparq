# Command-line reference

The installed entry point is `oparq`; `python -m oparq` also works. From the
checkout, prefix commands with `uv run` and add `--extra duckdb` when needed.

## Inspect a plan

```bash
oparq plan input.parquet
oparq plan input.parquet --compression-level 3 --json
oparq plan input.parquet --algorithm all --full
```

`plan` only compares orders, so it never refuses an unknown source level:
it falls back to the codec's default level (or ZSTD when codecs differ),
uses those settings for every compared order including no sorting, and
prints them as `trial codec`. `benchmark` follows the same rule. Explicit
`--compression`/`--compression-level` values are used as given. `plan` loads
the source table into memory; use `fit` for bounded training rows.

## Learn and save one plan

```bash
oparq fit input/tree order.json \
  --algorithms codec_fast,portfolio,weighted \
  --sample-rows 250000 --sample-files 32 \
  --prefix event_date \
  --compression-manifest source-settings.json
```

`fit` always includes the input/prefix baseline and saves a reusable artifact.
Its bounded `--sample-rows` must be positive. `--overwrite` permits replacing
the plan artifact. Algorithm names are canonical, without aliases.

| Option | Default | Purpose |
| --- | --- | --- |
| `--sample-files N` | `32` | Training files spread across the inventory |
| `--sample-method row_groups\|head` | `row_groups` | Window start: a seeded random row group, or each file's first row |
| `--seed N` | `0` | Sampling seed |
| `--footer-files N` | `256` | Footers inspected for codec provenance; `0` inspects every file |
| `--validation-files N` | `4` | Held-out files checked after fitting; `0` disables |
| `--validation-rows N` | `100000` | Rows per held-out window |

`fit` prints the min/mean/max held-out savings against input order; they are
stored in the plan as `validation`. See [cloud storage](cloud-storage.md).

`SOURCE` may be a Delta Lake or Iceberg table (its root or a directory inside
it): only the current snapshot's files are sampled, and `fit` then prints the
table, the snapshot, and ready-to-run maintenance commands for the plan. See
[Delta Lake and Iceberg tables](table-formats.md).

| Option | Purpose |
| --- | --- |
| `--iceberg-catalog NAME` | Load `SOURCE` as `namespace.table` from this PyIceberg catalog |
| `--catalog-property KEY=VALUE` | PyIceberg catalog property, e.g. `uri=https://...` (repeatable) |
| `--storage-option KEY=VALUE` | delta-rs storage option, or PyIceberg FileIO property for an Iceberg directory (repeatable) |
| `--spark-table CATALOG.NAMESPACE.TABLE` | Table name used in the printed Spark SQL |
| `--table-target-file-size SIZE` | File size requested in the printed maintenance |

```bash
oparq fit s3://bucket/warehouse/events order.json --storage-option AWS_REGION=eu-west-1
oparq fit db.events order.json --iceberg-catalog prod --spark-table prod.db.events
```

## Rewrite a file or a partitioned tree

```bash
oparq rewrite input.parquet optimized.parquet \
  --compression-manifest source-settings.json

oparq rewrite s3://source-bucket/events gs://destination-bucket/events \
  --plan order.json --engine duckdb --memory-limit 6GB \
  --compression-manifest source-settings.json
```

A tree destination requires a saved plan. DuckDB also requires fixed keys
and the optional extra. The default Arrow engine can select keys for one
file. `--force-rewrite` disables copy/skip and non-growth guards;
`--overwrite` permits replacing destination files.

Tree rewrites (a directory to a directory) also accept:

| Option | Default | Purpose |
| --- | --- | --- |
| `--workers N` | `1` | Files rewritten concurrently; `0` is one per CPU |
| `--memory-budget SIZE` | 70% of memory | Bound on estimated in-flight decoded bytes, e.g. `48GB` |
| `--shard INDEX/COUNT` | all files | Disjoint path-hash split for several machines |
| `--checkpoint PATH` | `DESTINATION/_oparq/checkpoint` | Where per-file resume markers go |
| `--no-checkpoint` | off | Write no markers and resume nothing |
| `--progress` | off | One line per finished file (or partition) on stderr |
| `--scope file\|partition` | `file` | `partition` sorts across each leaf directory's files into a new tree |
| `--target-file-size SIZE` | `512MiB` | Approximate output file size for `--scope partition` |
| `--max-file-size SIZE` | 1.25 × target | Size cap for `--scope partition` output files |

Rerunning the same command resumes: files with a matching marker are counted
as `resumed=` and not read again. These options are rejected for single-file
and consolidating rewrites.

`rewrite`, `plan` and `benchmark` refuse files of a Delta Lake, Iceberg or
Hudi table, at, above or below the source (and, for `rewrite`, the
destination). `rewrite --ignore-table-metadata` treats them as plain Parquet;
replacing a table's files breaks the table, so apply plans with `rewrite-table`
or the table's own maintenance instead ([Delta Lake and Iceberg tables](table-formats.md)).

## Rewrite a Delta Lake or Iceberg table

```bash
# Delta Lake (in-place atomic commit, like OPTIMIZE)
oparq rewrite-table s3://bucket/warehouse/events --plan order.json \
  --storage-option AWS_REGION=eu-west-1 --sort-backend duckdb --workers 4

# Apache Iceberg (atomic replace snapshot via PyIceberg catalog)
oparq rewrite-table db.events --plan order.json \
  --iceberg-catalog prod --catalog-property uri=https://catalog.example.com \
  --target-file-size 512MiB --update-sort-order

# Apache Iceberg metadata-only sort order update (no file rewrite)
oparq rewrite-table db.events --plan order.json \
  --iceberg-catalog prod --sort-order-only
```

`rewrite-table` executes a saved `--plan` against a Delta Lake table
(`tables.rewrite_delta`) or a catalog-backed Iceberg table
(`tables.rewrite_iceberg` or, with `--sort-order-only`,
`tables.apply_iceberg_sort_order`). Rerunning skips partitions oparq already
wrote with the same keys unless `--force` is passed.

| Option | Default | Purpose |
| --- | --- | --- |
| `--plan PATH` | required | Saved `RewritePlan` JSON from `oparq fit` |
| `--iceberg-catalog NAME` | none | Load `SOURCE` as `namespace.table` from this PyIceberg catalog |
| `--catalog-property KEY=VALUE` | none | PyIceberg catalog property (repeatable; requires `--iceberg-catalog`) |
| `--storage-option KEY=VALUE` | none | delta-rs storage option (repeatable; Delta tables only) |
| `--update-sort-order` | off | Also update the Iceberg table's default sort order metadata |
| `--sort-order-only` | off | Update Iceberg sort order metadata only without rewriting files |
| `--partitions SPEC` | all | Partition filter as `KEY=VALUE[,KEY=VALUE...]` or JSON object/list (repeatable); Iceberg values are coerced to each partition field's type |
| `--target-file-size SIZE` | `512MiB` | Approximate output file size |
| `--max-file-size SIZE` | `1.25×` target | Hard output file size cap (closes before a row group predicted to cross it) |
| `--sort-backend arrow\|duckdb` | `arrow` | In-memory Arrow or spilling DuckDB sorting (streams directly to output files) |
| `--workers N` | `1` | Partitions rewritten concurrently; `0` is one per CPU |
| `--memory-budget SIZE` | 70% RAM | Bound on estimated in-flight decoded bytes when `--workers > 1` |
| `--force` | off | Rewrite partitions even if oparq already wrote them with this plan |
| `--allow-growth` | off | Commit rewritten partitions even when output bytes are not smaller than input bytes |
| `--dry-run` | off | Preview affected partitions without writing files, committing, or updating sort order |
| `--progress` | off | Print one line per finished partition to stderr |
| `--shard INDEX/COUNT` | all | Disjoint canonical partition-key hash split for several machines |
| `--on-delete-files skip\|apply\|error` | `skip` | Iceberg partitions with active delete files (`apply` compacts position deletes; requires `--iceberg-catalog`) |
| `--compression CODEC` / `--compression-level N` | plan/table | Override output codec or compression level |
| `--row-group-size ROWS` | writer default | Rows per output Parquet row group |
| `--memory-limit SIZE` / `--temp-directory PATH` / `--max-temp-directory-size SIZE` / `--duckdb-threads N` | `6GB` / none / `18GB` / `4` | DuckDB execution controls when `--sort-backend duckdb` |
| `--max-attempts N` | `5` | Optimistic-commit retry attempts per partition |

Hudi tables do not support in-place Python rewrites; use `oparq fit` to print
Hudi's `run_clustering` SQL and writer properties.

Writer changes include `--compression CODEC`,
`--compression-level INTEGER|default|preserve`, and `--row-group-size ROWS`.
Both compression options default to `preserve`. Explicit settings/prefixes
can grow the output. No-key plans with preserved settings normally copy or
skip rather than re-encode.

## Control planning and execution cost

| Option | Purpose |
| --- | --- |
| `--algorithm NAME` | Single-file plan/rewrite strategy |
| `--prefix COL,COL` | Fixed ascending leading keys |
| `--include COL,COL` / `--exclude COL,COL` | Candidate selection |
| `--max-keys N` | Maximum total keys |
| `--fast-candidates N` / `--max-trials N` | Codec-fast search budget |
| `--sample-rows N` | Profile budget; `0` profiles all rows on applicable commands |
| `--full` | Plan with every row instead of profile, run, and trial samples |
| `--trial-sample-rows N` / `--run-sample-rows N` | Trial/proxy budgets |
| `--sort-backend auto|arrow|rank` | Native Arrow sort implementation |
| `--gather-threads N` | `0` automatic; `1` serial |
| `--in-memory-sort` | Materialize the full reordered Arrow table |
| `--memory-limit SIZE` / `--temp-directory PATH` | DuckDB execution controls |

Execution controls do not make a byte-copy decision into a sort. Saved plans
skip algorithm search; a command-line search option does not relearn them.
Use `oparq COMMAND --help` for each command's supported options.

## Controlled comparison

```bash
oparq benchmark input.parquet \
  --algorithms none,codec_fast,portfolio \
  --compression-level 1 --row-group-size 1000000 --rows 500000
```

`--rows 0` uses all loaded rows; bounded `--rows` results are not full-input
claims. This command loads input into memory. Repository benchmark runners
provide full-corpus bounded external sorting and separate exact per-file
engine comparisons; see [benchmarks](benchmarks.md).
