"""Learn an oparq plan on Delta Lake and Iceberg tables, then apply it with their tools.

Run as is, the script builds two small demo tables in a temporary directory
and goes through every step:

    pip install "oparq[delta,iceberg]" sqlalchemy
    python examples/table_maintenance.py            # add --rows 2000000 for a bigger demo

On your own tables, keep the step functions and replace the demo tables:

    delta_steps("s3://bucket/warehouse/events", storage_options={"AWS_REGION": "eu-west-1"})
    iceberg_steps(load_catalog("prod").load_table("db.events"), spark_table="prod.db.events")

oparq only reads a table to learn its plan. The tables' own transactions
commit every change, so readers see the old files or the new ones, never a
mix, and older versions stay readable until VACUUM / snapshot expiry.
"""

from __future__ import annotations

import argparse
import random
import shutil
import tempfile
from pathlib import Path

import pyarrow as pa

import oparq
from oparq import tables


# --- Delta Lake ------------------------------------------------------------------

def delta_bytes(uri: str, storage_options: dict | None = None) -> int:
    from deltalake import DeltaTable

    actions = pa.table(DeltaTable(uri, storage_options=storage_options).get_add_actions(flatten=True))
    return sum(actions.column("size_bytes").to_pylist())


def delta_steps(uri: str, storage_options: dict | None = None) -> oparq.RewritePlan:
    from deltalake import DeltaTable

    # 1. Learn. Only the files of the table's current version are sampled
    #    (files removed by earlier overwrites or OPTIMIZE are ignored), and the
    #    plan records the table and version it was learned on.
    table = DeltaTable(uri, storage_options=storage_options)
    plan = oparq.fit_dataset(table)
    print(f"Delta plan: sort by {', '.join(plan.sort_keys) or 'input order'} "
          f"(learned on version {plan.table['snapshot']}, {plan.table['files']} files)")
    if not plan.sort_keys:
        return plan
    for label, command in tables.table_commands(plan).items():
        print(f"  # {label}\n  {command}")

    # 2a. In-place OPTIMIZE with Z-order: delta-rs (or Spark) rewrites the files.
    #     Z-order interleaves its columns instead of sorting, so it applies only
    #     the plan's leading key. Shown on a copy, to compare with 2b.
    copy = f"{uri}-zorder"
    if "://" not in uri:
        shutil.copytree(uri, copy)
        DeltaTable(copy).optimize.z_order(tables.zorder_columns(plan))
        print(f"  Z-order on {tables.zorder_columns(plan)}: "
              f"{delta_bytes(uri):,} -> {delta_bytes(copy):,} bytes")

    # 2b. The whole plan: each partition's live files are sorted, written beside
    #     them, and swapped in by a delta-rs commit marked dataChange=false (like
    #     OPTIMIZE). The commit fails rather than overwrite a concurrent change.
    result = tables.rewrite_delta(table, plan, target_file_size="512MiB")
    print(f"  sorted rewrite: {result.bytes_before:,} -> {result.bytes_after:,} bytes "
          f"in {len(result.partitions)} partition commits (now version {result.version})")
    # Replaced files stay on storage for time travel until you VACUUM:
    #   DeltaTable(uri).vacuum(retention_hours=168, dry_run=False)
    return plan


def delta_with_spark(plan: oparq.RewritePlan, table_name: str) -> None:
    """The same Z-order from PySpark, e.g. on Databricks or EMR."""

    from pyspark.sql import SparkSession

    spark = (SparkSession.builder
             .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
             .config("spark.sql.catalog.spark_catalog",
                     "org.apache.spark.sql.delta.catalog.DeltaCatalog")
             .getOrCreate())
    spark.sql(tables.delta_optimize_sql(plan, table_name)).show(truncate=False)


# --- Apache Iceberg --------------------------------------------------------------

def iceberg_bytes(table) -> int:
    return sum(table.inspect.files().column("file_size_in_bytes").to_pylist())


def iceberg_steps(table, spark_table: str | None = None) -> oparq.RewritePlan:
    from pyiceberg.expressions import AlwaysTrue, And, EqualTo, IsNull

    # 1. Learn from the current snapshot. Columns take the table's current
    #    names (renames are followed by field id), identity partition columns
    #    are never chosen, and a codec level set in the table's properties is
    #    used to compare orders.
    plan = oparq.fit_dataset(table)
    print(f"Iceberg plan: sort by {', '.join(plan.sort_keys) or 'input order'} "
          f"(snapshot {plan.table['snapshot']}, {plan.table['files']} files)")
    if not plan.sort_keys:
        return plan

    # 2. Make it the table's sort order: a metadata-only commit. Engines that
    #    honour it (Spark and Flink writes, rewrite_data_files) now sort by it.
    tables.apply_iceberg_sort_order(table, plan)
    table.refresh()

    # 3a. Production: Spark's rewrite_data_files sorts every file and commits
    #     a "replace" snapshot (no data change). See iceberg_with_spark below.
    name = spark_table or f"{plan.table['catalog']}.{plan.table['identifier']}"
    print("  # Spark SQL\n  " + tables.iceberg_rewrite_sql(
        plan, name, target_file_size="512MiB").replace("\n", "\n  "))

    # 3b. Without Spark, for tables that fit in memory one partition at a time:
    #     read a partition, sort it, overwrite it. PyIceberg commits this as a
    #     data change (delete + append), and it fails if the table changed.
    before = iceberg_bytes(table)
    identity = plan.table["partition_columns"]
    partitions = {tuple(row[name] for name in identity)
                  for row in table.inspect.partitions().column("partition").to_pylist()}
    for values in sorted(partitions, key=str):
        condition = AlwaysTrue()
        for column, value in zip(identity, values):
            term = IsNull(column) if value is None else EqualTo(column, value)
            condition = term if isinstance(condition, AlwaysTrue) else And(condition, term)
        rows = table.scan(row_filter=condition).to_arrow()
        table.overwrite(tables.sort_rows(rows, plan), overwrite_filter=condition)
    table.refresh()
    print(f"  PyIceberg sorted overwrite: {before:,} -> {iceberg_bytes(table):,} bytes "
          f"in {len(partitions)} partitions")
    # PyIceberg's target-file-size counts uncompressed Arrow bytes, so its
    # files are smaller than Spark's for the same setting.
    return plan


def iceberg_with_spark(plan: oparq.RewritePlan, table_name: str) -> None:
    """Run the plan with Spark's procedure; table_name is catalog.namespace.table."""

    from pyspark.sql import SparkSession

    catalog = table_name.split(".", 1)[0]
    spark = (SparkSession.builder
             # Match the runtime to your Spark, Scala and Iceberg versions.
             .config("spark.jars.packages",
                     "org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.10.0")
             .config("spark.sql.extensions",
                     "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
             .config(f"spark.sql.catalog.{catalog}", "org.apache.iceberg.spark.SparkCatalog")
             .config(f"spark.sql.catalog.{catalog}.type", "rest")       # or glue, hive, hadoop
             .config(f"spark.sql.catalog.{catalog}.uri", "https://catalog.example.com")
             .getOrCreate())
    # Future writes use the plan's order, then existing files are rewritten.
    spark.sql(tables.iceberg_write_order_sql(plan, table_name))
    spark.sql(tables.iceberg_rewrite_sql(plan, table_name, target_file_size="512MiB")).show()


# --- Demo tables -----------------------------------------------------------------

def demo_rows(seed: int, rows: int) -> pa.Table:
    rng = random.Random(seed)
    users = [rng.randrange(5_000) for _ in range(200)]
    pages = [f"https://shop.example.com/{section}/{item}"
             for section in ("home", "search", "product", "cart") for item in range(60)]
    return pa.table({
        "region": [rng.choice(("eu", "us", "apac")) for _ in range(rows)],
        "user_id": pa.array([rng.choice(users) for _ in range(rows)], pa.int64()),
        "status": [rng.choices(("ok", "redirect", "error"), (90, 7, 3))[0] for _ in range(rows)],
        "url": [rng.choice(pages) for _ in range(rows)],
        "latency_ms": pa.array([int(rng.expovariate(1 / 80)) for _ in range(rows)], pa.int32()),
    })


def demo_delta(directory: Path, rows: int) -> str:
    from deltalake import write_deltalake

    uri = str(directory / "delta_events")
    for batch in range(4):  # several appends: small files, as streaming writers leave them
        write_deltalake(uri, demo_rows(batch, rows // 4), partition_by=["region"], mode="append")
    return uri


def demo_iceberg(directory: Path, rows: int):
    from pyiceberg.catalog.sql import SqlCatalog

    catalog = SqlCatalog("demo", uri=f"sqlite:///{directory}/catalog.db",
                         warehouse=directory.as_uri())
    catalog.create_namespace("web")
    table = catalog.create_table("web.events", schema=demo_rows(0, 1).schema,
                                 properties={"write.parquet.compression-level": "3"})
    with table.update_spec() as spec:
        spec.add_identity("region")
    for batch in range(4):
        table.append(demo_rows(10 + batch, rows // 4))
    return catalog.load_table("web.events")


def main(directory: Path | None = None, rows: int = 200_000) -> None:
    with tempfile.TemporaryDirectory(prefix="oparq-tables-") as scratch:
        root = Path(directory or scratch)
        delta_steps(demo_delta(root, rows))
        print()
        iceberg_steps(demo_iceberg(root, rows), spark_table="spark_catalog.web.events")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=200_000, help="rows per demo table")
    main(rows=parser.parse_args().rows)
