"""Delta Lake and Iceberg tables: detection, guarded rewrites, fitting, maintenance."""

from __future__ import annotations

import datetime
import importlib.util
import io
import json
import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as fs
import pyarrow.parquet as pq

import oparq
from oparq import tables
from oparq.cli import main
from oparq.models import RewritePlan
from oparq.storage import TableFormatError, find_table, inventory_parquet

HAS_DELTA = importlib.util.find_spec("deltalake") is not None
HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None
HAS_ICEBERG = (importlib.util.find_spec("pyiceberg") is not None
               and importlib.util.find_spec("sqlalchemy") is not None)


def _rows(seed: int, rows: int = 4000, regions=("eu west", "us", "ap/south")) -> pa.Table:
    rng = random.Random(seed)
    return pa.table({
        "region": [rng.choice(regions) for _ in range(rows)],
        "user_id": pa.array([rng.randrange(200) for _ in range(rows)], pa.int64()),
        "status": [rng.choice(["ok", "ok", "ok", "fail", "retry"]) for _ in range(rows)],
        "url": [f"https://example.com/p/{rng.randrange(40)}" for _ in range(rows)],
        "amount": [rng.random() for _ in range(rows)],
    })


def _plan(keys=("status", "user_id"), table=None, value_order="natural",
          null_placement="at_end") -> RewritePlan:
    return RewritePlan(
        algorithm="codec_fast", sort_keys=tuple(keys), prefix_keys=(),
        column_types=tuple((name, "string") for name in keys),
        value_order=value_order, null_placement=null_placement, table=table)


def _sorted(table: pa.Table) -> pa.Table:
    names = sorted(table.column_names)
    return table.select(names).sort_by([(name, "ascending") for name in names])


class DetectionTests(unittest.TestCase):
    """Plain filesystem markers: no table library is needed."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def _parquet(self, relative: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(_rows(0, 50), path)
        return path

    def _delta(self, name="table") -> Path:
        table = self.root / name
        (table / "_delta_log").mkdir(parents=True)
        (table / "_delta_log" / "00000000000000000000.json").write_text("{}\n")
        self._parquet(f"{name}/region=us/part-0.parquet")
        return table

    def test_delta_root_partition_and_file_are_refused(self):
        self.assertIs(oparq.TableFormatError, TableFormatError)
        self.assertIs(tables.TableFormatError, TableFormatError)
        table = self._delta()
        for source in (table, table / "region=us", table / "region=us" / "part-0.parquet"):
            with self.subTest(source=source.name):
                with self.assertRaises(TableFormatError) as raised:
                    inventory_parquet(source)
                self.assertEqual(raised.exception.table_format, "delta")
                self.assertEqual(raised.exception.root, str(table))
                self.assertIn("ignore_table_metadata", str(raised.exception))

    def test_table_below_a_listed_directory_is_refused(self):
        table = self._delta("warehouse/events")
        self._parquet("warehouse/plain/part-0.parquet")
        with self.assertRaises(TableFormatError) as raised:
            inventory_parquet(self.root / "warehouse")
        self.assertEqual(raised.exception.root, str(table))

    def test_iceberg_and_hudi_markers(self):
        iceberg = self.root / "ice"
        (iceberg / "metadata").mkdir(parents=True)
        (iceberg / "metadata" / "00001-abc.metadata.json").write_text("{}")
        self._parquet("ice/data/part-0.parquet")
        hudi = self.root / "hudi"
        (hudi / ".hoodie").mkdir(parents=True)
        self._parquet("hudi/part-0.parquet")
        local = fs.LocalFileSystem()
        self.assertEqual(find_table(local, str(iceberg / "data")), ("iceberg", str(iceberg)))
        self.assertEqual(find_table(local, str(hudi)), ("hudi", str(hudi)))
        with self.assertRaises(TableFormatError):
            inventory_parquet(iceberg)
        with self.assertRaises(TableFormatError) as raised:
            inventory_parquet(hudi)
        self.assertEqual(raised.exception.table_format, "hudi")

    def test_a_plain_metadata_directory_is_not_a_table(self):
        self._parquet("data/metadata/part-0.parquet")
        self._parquet("data/other/part-0.parquet")
        self.assertEqual(len(inventory_parquet(self.root / "data").files), 2)
        self.assertIsNone(find_table(fs.LocalFileSystem(), str(self.root / "data" / "metadata")))

    def test_override_reads_table_files_as_plain_parquet(self):
        table = self._delta()
        inventory = inventory_parquet(table, ignore_table_metadata=True)
        self.assertEqual(len(inventory.files), 1)
        self.assertEqual(oparq.read_parquet(table, ignore_table_metadata=True).num_rows, 50)
        with self.assertRaises(TableFormatError):
            oparq.read_parquet(table)

    def test_rewrites_refuse_sources_and_destinations_in_tables(self):
        table = self._delta()
        plain = self._parquet("plain/region=us/part-0.parquet").parent.parent
        plan = oparq.fit(_rows(1, 500), compression="zstd", compression_level=1)
        with self.assertRaises(TableFormatError):
            oparq.rewrite_dataset(table, self.root / "out", plan=plan)
        with self.assertRaises(TableFormatError):
            oparq.rewrite_dataset(plain, table / "copy", plan=plan, compression_level=None)
        with self.assertRaises(TableFormatError):
            oparq.rewrite(plain / "region=us" / "part-0.parquet",
                          table / "region=us" / "part-9.parquet", compression_level=None)
        with self.assertRaises(TableFormatError):
            oparq.rewrite(table, self.root / "out.parquet", compression_level=None)
        result = oparq.rewrite_dataset(table, self.root / "out", plan=plan, compression_level=None,
                                       ignore_table_metadata=True, checkpoint=False)
        self.assertEqual(len(result.files), 1)

    def test_cli_rewrite_reports_the_table_and_the_override(self):
        table = self._delta()
        plan_path = self.root / "plan.json"
        oparq.fit(_rows(1, 500), compression="zstd", compression_level=1).save(plan_path)
        with self.assertRaises(SystemExit) as raised, redirect_stdout(io.StringIO()):
            with patch("sys.stderr", new_callable=io.StringIO) as error:
                main(["rewrite", str(table), str(self.root / "out"), "--plan", str(plan_path)])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("Delta Lake table", error.getvalue())
        output = io.StringIO()
        with redirect_stdout(output):
            main(["rewrite", str(table), str(self.root / "out"), "--plan", str(plan_path),
                  "--ignore-table-metadata", "--compression-level", "default", "--no-checkpoint"])
        self.assertIn("files: 1", output.getvalue())


class CommandTests(unittest.TestCase):
    """Plan translation needs no table library either."""

    def test_iceberg_sql(self):
        plan = _plan(("status", "user id"), table={"format": "iceberg", "identifier": "db.events",
                                                   "catalog": "prod", "location": "s3://b/e"})
        self.assertEqual(tables.iceberg_sort_order(plan),
                         "status ASC NULLS LAST, `user id` ASC NULLS LAST")
        self.assertEqual(
            tables.iceberg_rewrite_sql(plan, target_file_size="512MiB", where="day = '2024-01-01'"),
            "CALL prod.system.rewrite_data_files(\n"
            "  table => 'db.events',\n"
            "  strategy => 'sort',\n"
            "  sort_order => 'status ASC NULLS LAST, `user id` ASC NULLS LAST',\n"
            "  options => map('rewrite-all', 'true', 'partial-progress.enabled', 'true', "
            "'target-file-size-bytes', '536870912'),\n"
            "  where => 'day = \\'2024-01-01\\''\n)")
        self.assertEqual(tables.iceberg_write_order_sql(plan, "cat.db.t"),
                         "ALTER TABLE cat.db.t WRITE ORDERED BY status ASC NULLS LAST, "
                         "`user id` ASC NULLS LAST")
        first = _plan(("a",), null_placement="at_start")
        self.assertEqual(tables.iceberg_sort_order(first), "a ASC NULLS FIRST")
        with self.assertRaisesRegex(ValueError, "Spark catalog"):
            tables.iceberg_rewrite_sql(_plan(table={"format": "iceberg", "identifier": "db.t"}))
        with self.assertRaisesRegex(ValueError, "catalog.namespace.table"):
            tables.iceberg_rewrite_sql(_plan(), "events")

    def test_delta_sql_and_zorder_columns(self):
        plan = _plan(("status", "user_id", "url"),
                     table={"format": "delta", "location": "s3://bucket/events"})
        self.assertEqual(tables.zorder_columns(plan), ["status"])
        self.assertEqual(tables.zorder_columns(plan, None), ["status", "user_id", "url"])
        self.assertEqual(tables.delta_optimize_sql(plan),
                         "OPTIMIZE delta.`s3://bucket/events` ZORDER BY (status)")
        self.assertEqual(tables.delta_optimize_sql(plan, "events", where="day = '1'", limit=2),
                         "OPTIMIZE events WHERE day = '1' ZORDER BY (status, user_id)")
        commands = tables.table_commands(plan, target_file_size="256MiB")
        self.assertIn("oparq.tables.rewrite_delta('s3://bucket/events', plan, "
                      "target_file_size=268435456)", commands.values())
        with self.assertRaisesRegex(ValueError, "fitted on a delta"):
            tables.iceberg_rewrite_sql(plan, "c.db.t")

    def test_unexpressible_plans_are_refused(self):
        with self.assertRaisesRegex(ValueError, "frequency"):
            tables.iceberg_sort_order(_plan(value_order="frequency"))
        with self.assertRaisesRegex(ValueError, "input order"):
            tables.zorder_columns(_plan(keys=()))
        with self.assertRaisesRegex(ValueError, "not fitted on"):
            tables.table_commands(_plan())

    def test_plan_round_trip_keeps_the_table(self):
        info = {"format": "delta", "location": "s3://b/t", "snapshot": 7, "files": 3}
        plan = oparq.fit(_rows(2, 800), compression="zstd", compression_level=1)
        plan = RewritePlan.from_dict({**plan.as_dict(), "table": info})
        with tempfile.TemporaryDirectory() as directory:
            plan.save(Path(directory) / "plan.json")
            self.assertEqual(RewritePlan.load(Path(directory) / "plan.json").table, info)

    def test_delta_stats_bounds(self):
        stats = json.loads(tables._delta_stats(pa.table({
            "n": pa.array([3, None, -2], pa.int64()),
            "s": ["b", "a", None],
            "long": ["x" * 40, "y", "z"],
            "f": [1.0, float("nan"), 2.0],
            "d": [datetime.date(2024, 1, 2), datetime.date(2024, 1, 1), None],
            "ts": pa.array([1_000_500, 2_000_001, None], pa.timestamp("us", "UTC")),
        })))
        self.assertEqual(stats["numRecords"], 3)
        self.assertEqual(stats["minValues"], {"n": -2, "s": "a", "d": "2024-01-01",
                                              "ts": "1970-01-01T00:00:01.000Z"})
        self.assertEqual(stats["maxValues"], {"n": 3, "s": "b", "d": "2024-01-02",
                                              "ts": "1970-01-01T00:00:02.001Z"})
        self.assertEqual(stats["nullCount"], {"n": 1, "s": 1, "long": 0, "f": 0, "d": 1, "ts": 1})


@unittest.skipUnless(HAS_DELTA, "deltalake is not installed")
class DeltaTests(unittest.TestCase):
    def setUp(self):
        from deltalake import DeltaTable, write_deltalake

        self.DeltaTable = DeltaTable
        self.write_deltalake = write_deltalake
        self.directory = tempfile.TemporaryDirectory()
        self.uri = str(Path(self.directory.name, "events"))
        for seed in range(4):
            write_deltalake(self.uri, _rows(seed), partition_by=["region"], mode="append")

    def tearDown(self):
        self.directory.cleanup()

    def test_fit_reads_only_live_files(self):
        # Overwritten files stay on disk until VACUUM; fitting must not see them.
        stale = _rows(9).set_column(2, "status", pa.array(["stale"] * 4000))
        self.write_deltalake(self.uri, stale, partition_by=["region"], mode="append")
        self.write_deltalake(self.uri, _rows(10), partition_by=["region"], mode="overwrite")
        live = self.DeltaTable(self.uri).file_uris()
        self.assertGreater(len(list(Path(self.uri).rglob("*.parquet"))), len(live))
        sample = oparq.sample_dataset(self.uri, sample_rows=100_000)
        self.assertNotIn("stale", sample.column("status").to_pylist())
        plan = oparq.fit_dataset(self.uri, sample_files=2, validation_files=1)
        self.assertEqual(plan.table["format"], "delta")
        self.assertEqual(plan.table["files"], len(live))
        self.assertEqual(plan.table["partition_columns"], ["region"])
        self.assertEqual(plan.table["snapshot"], self.DeltaTable(self.uri).version())
        self.assertIn("compression_note", plan.table)
        self.assertNotIn("region", dict(plan.column_types))
        self.assertTrue(plan.sort_keys)

    def test_partition_directory_object_and_delta_storage(self):
        partition = next(Path(self.uri).glob("region=eu*"))
        plan = oparq.fit_dataset(partition, compression_level=None, validation_files=0)
        self.assertEqual((plan.table["files"], plan.table["table_files"]), (4, 12))
        table = self.DeltaTable(self.uri)
        source = tables.from_delta(table)
        self.assertEqual(len(source.files), 12)
        self.assertTrue(all(Path(path).exists() for path in source.files))
        # Remote tables are read through delta-rs storage, rooted at the table.
        with patch.object(tables, "_is_local", return_value=False):
            remote = tables.from_delta(table)
        self.assertEqual(remote.root, "")
        self.assertTrue(remote.files[0].startswith("region="))
        sample = oparq.sample_dataset(remote, sample_rows=2000, sample_files=3)
        self.assertEqual(sample.num_rows, 2000)
        # A single live file can be fitted; a removed file inside the table cannot.
        live_file = source.files[0]
        single = oparq.fit_dataset(live_file, compression_level=None, validation_files=0)
        self.assertEqual((single.table["files"], single.table["table_files"]), (1, 12))
        self.write_deltalake(self.uri, _rows(11), partition_by=["region"], mode="overwrite")
        with self.assertRaises(FileNotFoundError):
            oparq.fit_dataset(live_file, compression_level=None, validation_files=0)

    def test_rewrite_delta_unpartitioned_remote_and_null_placement(self):
        uri = str(Path(self.directory.name, "unpartitioned"))
        for seed in range(2):
            self.write_deltalake(uri, _rows(seed, 500), mode="append")
        before = self.DeltaTable(uri).to_pyarrow_table()
        plan_end = _plan(("status", "user_id"), null_placement="at_end")
        with patch.object(tables, "_is_local", return_value=False):
            result = tables.rewrite_delta(uri, plan_end, compression="zstd", compression_level=1)
        self.assertEqual(len(result.partitions), 1)
        self.assertEqual(result.partitions[0].partition, {})
        self.assertFalse(result.partitions[0].skipped)
        self.assertTrue(_sorted(before).equals(_sorted(self.DeltaTable(uri).to_pyarrow_table())))
        rerun_same = tables.rewrite_delta(uri, plan_end, compression="zstd", compression_level=1)
        self.assertTrue(rerun_same.partitions[0].skipped)
        plan_start = _plan(("status", "user_id"), null_placement="at_start")
        rerun_diff = tables.rewrite_delta(uri, plan_start, compression="zstd", compression_level=1,
                                          allow_growth=True)
        self.assertFalse(rerun_diff.partitions[0].skipped)

    def test_rewrite_delta_sorts_and_keeps_every_row(self):
        table = self.DeltaTable(self.uri)
        before = table.to_pyarrow_table()
        version = table.version()
        plan = _plan(("status", "user_id"))
        result = tables.rewrite_delta(self.uri, plan, target_file_size="40KB",
                                      compression="zstd", compression_level=3)
        self.assertEqual(len(result.partitions), 3)
        self.assertTrue(all(item.files_removed == 4 and item.files_added >= 1
                            for item in result.partitions))
        self.assertLess(result.bytes_after, result.bytes_before)
        table = self.DeltaTable(self.uri)
        self.assertTrue(_sorted(before).equals(_sorted(table.to_pyarrow_table())))
        self.assertEqual(self.DeltaTable(self.uri, version=version).to_pyarrow_table().num_rows,
                         before.num_rows)
        self.assertEqual(table.history(1)[0]["oparq.operation"], "sorted rewrite")
        for uri in table.file_uris():
            data = pq.read_table(uri)
            order = pc.sort_indices(data, sort_keys=[("status", "ascending"),
                                                     ("user_id", "ascending")])
            self.assertTrue(order.equals(pa.array(range(data.num_rows), pa.uint64())))
        expected = pc.sum(pc.equal(before["user_id"], 7)).as_py()
        self.assertEqual(table.to_pyarrow_table(filters=[("user_id", "=", 7)]).num_rows, expected)
        rerun = tables.rewrite_delta(self.uri, plan)
        self.assertTrue(all(item.skipped for item in rerun.partitions))
        only = tables.rewrite_delta(self.uri, plan, partitions=[{"region": "ap/south"}], force=True)
        self.assertEqual([item.partition for item in only.partitions], [{"region": "ap/south"}])

    def test_rewrite_delta_partition_types_and_nulls(self):
        uri = str(Path(self.directory.name, "typed"))
        data = pa.table({"day": [datetime.date(2024, 1, 1), None, datetime.date(2024, 1, 2)] * 50,
                         "n": pa.array([1, 2, None] * 50, pa.int64()),
                         "flag": [True, False, None] * 50, "x": list(range(150))})
        self.write_deltalake(uri, data, partition_by=["day", "n", "flag"])
        self.write_deltalake(uri, data, partition_by=["day", "n", "flag"], mode="append")
        result = tables.rewrite_delta(uri, _plan(("x",)), compression="zstd", compression_level=1)
        self.assertEqual(len(result.partitions), 3)
        self.assertTrue(_sorted(pa.concat_tables([data, data])).equals(
            _sorted(self.DeltaTable(uri).to_pyarrow_table())))

    def _with_concurrent(self, action):
        original = tables._write_sorted_partition
        done = []

        def write_partition(*args, **kwargs):
            result = original(*args, **kwargs)
            if not done:
                done.append(True)
                action()
            return result

        return patch.object(tables, "_write_sorted_partition", write_partition), done

    def test_concurrent_append_is_kept(self):
        extra = _rows(20, 10, regions=("us",))
        before = self.DeltaTable(self.uri).to_pyarrow_table().num_rows
        ctx, done = self._with_concurrent(lambda: self.write_deltalake(
            self.uri, extra, partition_by=["region"], mode="append"))
        with ctx:
            tables.rewrite_delta(self.uri, _plan(), partitions=[{"region": "us"}],
                                 compression="zstd", compression_level=1)
        self.assertTrue(done)
        self.assertEqual(self.DeltaTable(self.uri).to_pyarrow_table().num_rows, before + 10)

    def test_concurrent_compaction_aborts_without_duplicates(self):
        before = self.DeltaTable(self.uri).to_pyarrow_table()
        ctx, done = self._with_concurrent(lambda: self.DeltaTable(self.uri).optimize.compact())
        with ctx:
            with self.assertRaisesRegex(RuntimeError, "changed while it was rewritten"):
                tables.rewrite_delta(self.uri, _plan(), partitions=[{"region": "us"}],
                                     compression="zstd", compression_level=1)
        self.assertTrue(done)
        after = self.DeltaTable(self.uri).to_pyarrow_table()
        self.assertTrue(_sorted(before).equals(_sorted(after)))
        self.assertEqual(list(Path(self.uri).rglob("*-oparq.parquet")), [])

    def test_unknown_commit_failure_keeps_written_files(self):
        from deltalake import DeltaTable

        def fail(*args, **kwargs):
            raise OSError("connection reset while committing")

        before = self.DeltaTable(self.uri).to_pyarrow_table()
        with patch.object(DeltaTable, "create_write_transaction", fail):
            with self.assertRaisesRegex(OSError, "connection reset"):
                tables.rewrite_delta(self.uri, _plan(), partitions=[{"region": "us"}],
                                     compression="zstd", compression_level=1)
        # The outcome of the commit is unknown, so its files are kept as orphans.
        self.assertEqual(len(list(Path(self.uri).rglob("*-oparq.parquet"))), 1)
        self.assertTrue(_sorted(before).equals(_sorted(self.DeltaTable(self.uri).to_pyarrow_table())))

    def test_refuses_deletion_vectors(self):
        table = self.DeltaTable(self.uri)
        with patch.object(type(table), "protocol", return_value=type(
                "P", (), {"min_reader_version": 3, "reader_features": ["deletionVectors"],
                          "writer_features": ["deletionVectors"]})()):
            with self.assertRaisesRegex(ValueError, "deletionVectors"):
                tables.rewrite_delta(table, _plan())

    def test_cli_fit_prints_table_maintenance(self):
        output = io.StringIO()
        destination = Path(self.directory.name, "plan.json")
        with redirect_stdout(output):
            main(["fit", self.uri, str(destination), "--sample-files", "2",
                  "--table-target-file-size", "128MiB"])
        text = output.getvalue()
        self.assertIn("table: Delta Lake", text)
        self.assertIn("12 live files", text)
        self.assertIn("oparq.tables.rewrite_delta(", text)
        self.assertIn("ZORDER BY (", text)
        self.assertEqual(RewritePlan.load(destination).table["format"], "delta")

    @unittest.skipUnless(HAS_DUCKDB, "duckdb is not installed")
    def test_rewrite_delta_duckdb_spilling_and_workers(self):
        before = self.DeltaTable(self.uri).to_pyarrow_table()
        plan = _plan()
        with tempfile.TemporaryDirectory() as spill:
            result = tables.rewrite_delta(
                self.uri, plan, target_file_size="16KiB",
                compression="zstd", compression_level=1,
                sort_backend="duckdb", memory_limit="256MB",
                temp_directory=spill, duckdb_threads=2, workers=2,
            )
        self.assertEqual(len(result.partitions), 3)
        self.assertTrue(all(not item.skipped for item in result.partitions))
        after = self.DeltaTable(self.uri).to_pyarrow_table()
        self.assertTrue(_sorted(before).equals(_sorted(after)))
        # Every written file is sorted by the plan keys.
        source = tables.from_delta(self.DeltaTable(self.uri))
        for path in source.files:
            piece = pq.read_table(path)
            expected = tables.sort_rows(piece, plan)
            self.assertTrue(piece.equals(expected))
        rerun = tables.rewrite_delta(self.uri, plan, sort_backend="duckdb", workers=2)
        self.assertTrue(all(item.skipped for item in rerun.partitions))

    def test_cli_rewrite_table_delta_end_to_end(self):
        before = self.DeltaTable(self.uri).to_pyarrow_table()
        plan_path = Path(self.directory.name, "plan.json")
        with redirect_stdout(io.StringIO()):
            main(["fit", self.uri, str(plan_path), "--sample-files", "4",
                  "--validation-files", "0"])

        # Rewrite a single partition via --partitions KEY=VALUE.
        first_out = io.StringIO()
        with redirect_stdout(first_out):
            main(["rewrite-table", self.uri, "--plan", str(plan_path),
                  "--partitions", "region=eu west", "--target-file-size", "16KiB",
                  "--workers", "2"])
        self.assertIn("table: Delta Lake", first_out.getvalue())
        self.assertIn("partitions: 1; rewritten=1 skipped=0", first_out.getvalue())
        self.assertIn("version:", first_out.getvalue())

        # Full table rewrite skips already-rewritten region=eu and rewrites the other 2.
        second_out = io.StringIO()
        with redirect_stdout(second_out):
            main(["rewrite-table", self.uri, "--plan", str(plan_path),
                  "--target-file-size", "16KiB"])
        self.assertIn("partitions: 3; rewritten=2 skipped=1", second_out.getvalue())

        # Data is preserved and every live file is sorted by the plan.
        after = self.DeltaTable(self.uri).to_pyarrow_table()
        self.assertTrue(_sorted(before).equals(_sorted(after)))
        plan = RewritePlan.load(plan_path)
        source = tables.from_delta(self.DeltaTable(self.uri))
        for path in source.files:
            piece = pq.read_table(path)
            self.assertTrue(piece.equals(tables.sort_rows(piece, plan)))

        # Rerun skips all; --force rewrites all.
        rerun_out = io.StringIO()
        with redirect_stdout(rerun_out):
            main(["rewrite-table", self.uri, "--plan", str(plan_path)])
        self.assertIn("partitions: 3; rewritten=0 skipped=3 (already_sorted=3)", rerun_out.getvalue())

        # --force without --allow-growth on the same target size hits no_size_reduction.
        no_gain_out = io.StringIO()
        no_gain_err = io.StringIO()
        with redirect_stdout(no_gain_out), patch("sys.stderr", no_gain_err):
            main(["rewrite-table", self.uri, "--plan", str(plan_path),
                  "--target-file-size", "16KiB", "--force", "--progress"])
        self.assertIn("no_size_reduction=3", no_gain_out.getvalue())
        self.assertIn("skipped (no_size_reduction)", no_gain_err.getvalue())

        # --allow-growth overrides no_size_reduction; --dry-run and --shard work.
        dry_out = io.StringIO()
        dry_err = io.StringIO()
        with redirect_stdout(dry_out), patch("sys.stderr", dry_err):
            main(["rewrite-table", self.uri, "--plan", str(plan_path),
                  "--dry-run", "--force", "--shard", "0/1", "--progress"])
        self.assertIn("(dry run, shard 0/1); candidates=3 skipped=0", dry_out.getvalue())
        self.assertIn("would rewrite", dry_err.getvalue())

        allow_out = io.StringIO()
        with redirect_stdout(allow_out):
            main(["rewrite-table", self.uri, "--plan", str(plan_path),
                  "--target-file-size", "16KiB", "--force", "--allow-growth"])
        self.assertIn("partitions: 3; rewritten=3 skipped=0", allow_out.getvalue())

        # Passing a partition subdirectory is refused in favor of root + --partitions.
        subdir = next(Path(self.uri).glob("region=eu*"))
        with self.assertRaises(SystemExit) as raised, patch("sys.stderr", new_callable=io.StringIO) as err:
            main(["rewrite-table", str(subdir), "--plan", str(plan_path)])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("--partitions", err.getvalue())

    @unittest.skipUnless(HAS_DUCKDB, "duckdb is not installed")
    def test_cli_rewrite_table_delta_duckdb_and_force(self):
        plan_path = Path(self.directory.name, "plan.json")
        _plan().save(plan_path)
        with tempfile.TemporaryDirectory() as spill:
            out = io.StringIO()
            with redirect_stdout(out):
                main(["rewrite-table", self.uri, "--plan", str(plan_path),
                      "--sort-backend", "duckdb", "--temp-directory", spill,
                      "--workers", "2", "--target-file-size", "16KiB",
                      "--storage-option", "AWS_REGION=us-east-1"])
            self.assertIn("partitions: 3; rewritten=3 skipped=0", out.getvalue())

            # Rerun skips all; --force rewrites all.
            rerun_out = io.StringIO()
            with redirect_stdout(rerun_out):
                main(["rewrite-table", self.uri, "--plan", str(plan_path)])
            self.assertIn("partitions: 3; rewritten=0 skipped=3", rerun_out.getvalue())

            force_out = io.StringIO()
            with redirect_stdout(force_out):
                main(["rewrite-table", self.uri, "--plan", str(plan_path), "--force"])
            self.assertIn("partitions: 3; rewritten=3 skipped=0", force_out.getvalue())


    def test_rewrite_delta_rolling_writer_cap_and_indexes(self):
        from oparq.storage import REBUILDS_BLOOM_FILTERS

        with self.assertRaisesRegex(ValueError, "max_file_size"):
            tables.rewrite_delta(
                self.uri, _plan(), target_file_size="32KiB", max_file_size="16KiB",
            )

        # Build a Delta table whose source Parquet files have page indexes (and bloom filters when supported).
        idx_dir = Path(self.directory.name) / "indexed_delta"
        rows = _rows(11, 3000, regions=("us",))
        self.write_deltalake(str(idx_dir), rows, partition_by=["region"], mode="append")
        dt = self.DeltaTable(str(idx_dir))
        writer_opts = {"compression": "zstd", "compression_level": 1, "write_page_index": True}
        if REBUILDS_BLOOM_FILTERS:
            writer_opts["bloom_filter_options"] = {"user_id": {"ndv": 64, "fpp": 0.01}}
        for uri in dt.file_uris():
            raw = pq.read_table(uri)
            pq.write_table(raw, uri, row_group_size=500, **writer_opts)

        # Verify DuckDB streams batches incrementally into _RollingWriter and preserves indexes.
        if HAS_DUCKDB:
            from oparq.compaction import _RollingWriter

            write_calls = []
            orig_write = _RollingWriter.write

            def spy_write(writer_self, tbl):
                write_calls.append(tbl.num_rows)
                return orig_write(writer_self, tbl)

            with patch.object(_RollingWriter, "write", spy_write):
                res = tables.rewrite_delta(
                    str(idx_dir), _plan(),
                    sort_backend="duckdb", memory_limit="256MB",
                    target_file_size="12KiB", max_file_size="16KiB",
                    row_group_size=500, allow_growth=True,
                    compression="zstd", compression_level=1,
                )
            self.assertGreater(len(write_calls), 0)
            self.assertEqual(sum(write_calls), rows.num_rows)
        else:
            res = tables.rewrite_delta(
                str(idx_dir), _plan(),
                target_file_size="12KiB", max_file_size="16KiB",
                row_group_size=500, allow_growth=True,
                compression="zstd", compression_level=1,
            )
        self.assertFalse(res.partitions[0].skipped)
        self.assertGreaterEqual(res.partitions[0].files_added, 2)
        reloaded = self.DeltaTable(str(idx_dir))
        self.assertTrue(_sorted(rows).equals(_sorted(reloaded.to_pyarrow_table())))
        for uri in reloaded.file_uris():
            size = Path(uri).stat().st_size
            self.assertLessEqual(size, 16 * 1024)
            meta = pq.read_metadata(uri)
            cols = [meta.row_group(0).column(i) for i in range(meta.row_group(0).num_columns)]
            self.assertTrue(any(
                getattr(c, "has_column_index", False) or getattr(c, "has_offset_index", False)
                for c in cols
            ))
            if REBUILDS_BLOOM_FILTERS:
                user_col = next(c for c in cols if c.path_in_schema == "user_id")
                self.assertIsNotNone(user_col.bloom_filter_offset)

    def test_rewrite_delta_workers_zero_and_memory_budget(self):
        with self.assertRaisesRegex(ValueError, "workers"):
            tables.rewrite_delta(self.uri, _plan(), workers=-1)
        with self.assertRaisesRegex(ValueError, "workers"):
            tables.rewrite_delta(self.uri, _plan(), workers=True)
        with self.assertRaisesRegex(ValueError, "invalid size"):
            tables.rewrite_delta(self.uri, _plan(), memory_budget="not-a-size")

        observed_budgets = []
        orig_run_tasks = tables.run_tasks

        def spy_run_tasks(tasks, *, workers, budget, **kwargs):
            observed_budgets.append((workers, budget))
            return orig_run_tasks(tasks, workers=workers, budget=budget, **kwargs)

        with patch.object(tables, "run_tasks", spy_run_tasks):
            res = tables.rewrite_delta(
                self.uri, _plan(), workers=0, memory_budget="512MiB",
                compression="zstd", compression_level=1,
            )
        self.assertEqual(len(res.partitions), 3)
        self.assertTrue(all(not item.skipped for item in res.partitions))
        if (os.cpu_count() or 1) > 1:
            self.assertEqual(len(observed_budgets), 1)
            self.assertEqual(observed_budgets[0][1], 512 * 1024 * 1024)

        # CLI accepts --workers 0, --max-file-size, and --memory-budget.
        plan_path = Path(self.directory.name, "p2-delta-plan.json")
        _plan().save(plan_path, overwrite=True)
        out = io.StringIO()
        with redirect_stdout(out):
            main([
                "rewrite-table", self.uri, "--plan", str(plan_path),
                "--workers", "0", "--target-file-size", "32KiB",
                "--max-file-size", "48KiB", "--memory-budget", "512MiB",
                "--force", "--allow-growth",
            ])
        self.assertIn("partitions: 3; rewritten=3 skipped=0", out.getvalue())

    def test_rewrite_delta_column_mapping(self):
        cm_dir = Path(self.directory.name) / "cm_events"
        for seed in range(2):
            self.write_deltalake(
                str(cm_dir), _rows(seed, 600, regions=("us", "eu")),
                partition_by=["region"], mode="append",
                configuration={
                    "delta.columnMapping.mode": "name",
                    "delta.minReaderVersion": "2",
                    "delta.minWriterVersion": "5",
                },
            )
        dt = self.DeltaTable(str(cm_dir))
        plan = _plan()
        result = tables.rewrite_delta(dt, plan, compression="zstd", compression_level=1, workers=2)
        self.assertEqual(len(result.partitions), 2)
        self.assertTrue(all(not item.skipped for item in result.partitions))
        # Verify PARQUET:field_id and physical column names are preserved in rewritten files.
        reloaded = self.DeltaTable(str(cm_dir))
        source = tables.from_delta(reloaded)
        self.assertEqual(len(source.files), 2)
        for path in source.files:
            schema = pq.read_schema(path)
            for field in schema:
                self.assertIn(b"PARQUET:field_id", field.metadata or {})
            logical = source.logical(pq.read_table(path))
            self.assertTrue(logical.equals(tables.sort_rows(logical, plan)))
        rerun = tables.rewrite_delta(reloaded, plan)
        self.assertTrue(all(item.skipped for item in rerun.partitions))

    def test_rewrite_delta_non_growth_guard(self):
        plan = _plan(("status", "user_id"))
        # First rewrite shrinks the 4-file partition into 1 sorted zstd file.
        first = tables.rewrite_delta(
            self.uri, plan, partitions=[{"region": "us"}],
            compression="zstd", compression_level=3,
        )
        self.assertFalse(first.partitions[0].skipped)
        version_before = self.DeltaTable(self.uri).version()

        # Rewriting the already-optimal single file with compression="none" grows it;
        # the non-growth guard must delete candidates and skip commit.
        guarded = tables.rewrite_delta(
            self.uri, plan, partitions=[{"region": "us"}],
            compression="none", compression_level=None, force=True,
        )
        self.assertEqual(len(guarded.partitions), 1)
        part = guarded.partitions[0]
        self.assertTrue(part.skipped)
        self.assertEqual(part.skip_reason, "no_size_reduction")
        self.assertEqual(part.files_removed, 0)
        self.assertEqual(part.files_added, 0)
        self.assertIsNone(part.version)
        self.assertEqual(part.bytes_after, part.bytes_before)
        self.assertEqual(guarded.bytes_before, 0)
        self.assertEqual(guarded.bytes_after, 0)
        self.assertIsNone(guarded.version)
        self.assertEqual(self.DeltaTable(self.uri).version(), version_before)
        live_uris = {Path(u).resolve() for u in self.DeltaTable(self.uri).file_uris()}
        on_disk = {p.resolve() for p in Path(self.uri).rglob("*-oparq.parquet")}
        self.assertTrue(on_disk <= live_uris)

        # Equal size (re-encoding the exact same sorted zstd file) is also guarded.
        equal = tables.rewrite_delta(
            self.uri, plan, partitions=[{"region": "us"}],
            compression="zstd", compression_level=3, force=True,
        )
        self.assertTrue(equal.partitions[0].skipped)
        self.assertEqual(equal.partitions[0].skip_reason, "no_size_reduction")
        self.assertEqual(self.DeltaTable(self.uri).version(), version_before)

        # allow_growth=True overrides the guard and commits.
        allowed = tables.rewrite_delta(
            self.uri, plan, partitions=[{"region": "us"}],
            compression="none", compression_level=None, force=True, allow_growth=True,
        )
        self.assertEqual(len(allowed.partitions), 1)
        self.assertFalse(allowed.partitions[0].skipped)
        self.assertIsNone(allowed.partitions[0].skip_reason)
        self.assertGreater(allowed.bytes_after, allowed.bytes_before)
        self.assertGreater(self.DeltaTable(self.uri).version(), version_before)

    def test_rewrite_delta_dry_run_progress_and_shard(self):
        plan = _plan(("status", "user_id"))
        version_before = self.DeltaTable(self.uri).version()

        # dry_run previews affected partitions without writing or committing.
        preview_events = []
        preview = tables.rewrite_delta(
            self.uri, plan, dry_run=True,
            progress=lambda item, done, total: preview_events.append((item, done, total)),
        )
        self.assertTrue(preview.dry_run)
        self.assertIsNone(preview.version)
        self.assertEqual(len(preview.partitions), 3)
        self.assertTrue(all(not p.skipped and p.skip_reason is None for p in preview.partitions))
        self.assertTrue(all(p.files_removed == 4 and p.files_added == 0 for p in preview.partitions))
        self.assertTrue(all(p.rows > 0 and p.bytes_before > 0 for p in preview.partitions))
        self.assertGreater(preview.bytes_before, 0)
        self.assertEqual([(d, t) for _, d, t in preview_events], [(1, 3), (2, 3), (3, 3)])
        self.assertEqual(self.DeltaTable(self.uri).version(), version_before)
        self.assertEqual(list(Path(self.uri).rglob("*-oparq.parquet")), [])

        # Invalid shard is rejected before doing work.
        with self.assertRaises(ValueError):
            tables.rewrite_delta(self.uri, plan, shard="3/3")
        with self.assertRaises(ValueError):
            tables.rewrite_delta(self.uri, plan, shard="bad")

        # Shards partition the table disjointly and cover every partition.
        seen_partitions = []
        for shard_index in range(3):
            progress_events = []
            res = tables.rewrite_delta(
                self.uri, plan, compression="zstd", compression_level=3,
                shard=f"{shard_index}/3", workers=2,
                progress=lambda item, done, total, ev=progress_events: ev.append((item, done, total)),
            )
            self.assertEqual(res.shard, (shard_index, 3))
            self.assertFalse(res.dry_run)
            self.assertEqual(
                [(d, t) for _, d, t in progress_events],
                [(i, len(res.partitions)) for i in range(1, len(res.partitions) + 1)],
            )
            for item in res.partitions:
                self.assertFalse(item.skipped)
                seen_partitions.append(item.partition["region"])
        self.assertEqual(sorted(seen_partitions), ["ap/south", "eu west", "us"])

        # dry_run after full rewrite reports all partitions as already_sorted.
        after_preview = tables.rewrite_delta(self.uri, plan, dry_run=True, shard=(0, 1))
        self.assertEqual(after_preview.shard, (0, 1))
        self.assertTrue(all(p.skipped and p.skip_reason == "already_sorted"
                            for p in after_preview.partitions))
        self.assertEqual(after_preview.bytes_before, 0)


@unittest.skipUnless(HAS_ICEBERG, "pyiceberg and sqlalchemy are not installed")
class IcebergTests(unittest.TestCase):
    def setUp(self):
        from pyiceberg.catalog.sql import SqlCatalog
        from pyiceberg.types import StringType

        self.directory = tempfile.TemporaryDirectory()
        warehouse = Path(self.directory.name)
        self.catalog = SqlCatalog("local", uri=f"sqlite:///{warehouse}/catalog.db",
                                  warehouse=warehouse.as_uri())
        self.catalog.create_namespace("db")
        table = self.catalog.create_table("db.events", schema=_rows(0).schema,
                                          properties={"write.parquet.compression-level": "3"})
        with table.update_spec() as update:
            update.add_identity("region")
        for seed in range(3):
            table.append(_rows(seed))
        with table.update_schema() as update:
            update.rename_column("status", "state")
            update.add_column("note", StringType())
        evolved = _rows(5).rename_columns(["region", "user_id", "state", "url", "amount"])
        table.append(evolved.append_column("note", pa.array(["n"] * evolved.num_rows)))
        self.table = self.catalog.load_table("db.events")

    def tearDown(self):
        self.directory.cleanup()

    def test_fit_uses_current_names_and_table_properties(self):
        plan = oparq.fit_dataset(self.table, sample_files=6, validation_files=2)
        self.assertEqual(plan.table["format"], "iceberg")
        self.assertEqual(plan.table["identifier"], "db.events")
        self.assertEqual(plan.table["catalog"], "local")
        self.assertEqual(plan.table["partition_columns"], ["region"])
        self.assertEqual(plan.table["files"], len(self.table.inspect.files()))
        self.assertIsNone(plan.table["compression_note"])
        self.assertEqual((plan.compression, plan.compression_level), ("zstd", 3))
        names = dict(plan.column_types)
        self.assertIn("state", names)
        self.assertIn("note", names)
        self.assertNotIn("status", names)
        self.assertNotIn("region", plan.sort_keys)

    def test_directory_and_partition_paths(self):
        location = self.table.location()
        plan = oparq.fit_dataset(location, validation_files=0)
        self.assertIsNone(plan.table["identifier"])
        self.assertEqual(plan.table["snapshot"], self.table.current_snapshot().snapshot_id)
        source, prefix = tables.open_table(location)
        partition = sorted({tables.TableSource.relative_path(source, path).split("/")[1]
                            for path in source.files})[0]
        directory = Path(source.root) / "data" / partition
        subset = oparq.fit_dataset(directory, validation_files=0)
        self.assertLess(subset.table["files"], plan.table["files"])
        self.assertEqual(subset.table["table_files"], plan.table["files"])
        with self.assertRaises(TableFormatError):
            oparq.read_parquet(location)

    def test_sort_order_and_commands(self):
        plan = oparq.fit_dataset(self.table, validation_files=0)
        tables.apply_iceberg_sort_order(self.table, plan)
        order = self.catalog.load_table("db.events").sort_order()
        schema = self.table.schema()
        self.assertEqual([schema.find_column_name(field.source_id) for field in order.fields],
                         list(plan.sort_keys))
        commands = tables.table_commands(plan)
        self.assertTrue(any(command.startswith("CALL local.system.rewrite_data_files(")
                            for command in commands.values()))

    def test_cli_with_catalog(self):
        warehouse = Path(self.directory.name)
        output = io.StringIO()
        with redirect_stdout(output):
            main(["fit", "db.events", str(warehouse / "plan.json"), "--iceberg-catalog", "local",
                  "--catalog-property", f"uri=sqlite:///{warehouse}/catalog.db",
                  "--catalog-property", f"warehouse={warehouse.as_uri()}",
                  "--spark-table", "spark_cat.db.events"])
        text = output.getvalue()
        self.assertIn("table: Iceberg db.events", text)
        self.assertIn("oparq.tables.rewrite_iceberg(", text)
        self.assertIn("CALL spark_cat.system.rewrite_data_files(", text)
        self.assertIn("ALTER TABLE spark_cat.db.events WRITE ORDERED BY", text)

    def test_cli_rewrite_table_iceberg_and_sort_order(self):
        from pyiceberg.table.snapshots import Operation

        warehouse = Path(self.directory.name)
        plan_path = warehouse / "plan.json"
        catalog_args = [
            "--iceberg-catalog", "local",
            "--catalog-property", f"uri=sqlite:///{warehouse}/catalog.db",
            "--catalog-property", f"warehouse={warehouse.as_uri()}",
        ]
        before = self.table.scan().to_arrow()
        snap_before = self.table.current_snapshot().snapshot_id
        with redirect_stdout(io.StringIO()):
            main(["fit", "db.events", str(plan_path), *catalog_args, "--validation-files", "0"])

        # Metadata-only sort order update leaves data snapshot untouched.
        sort_only = io.StringIO()
        with redirect_stdout(sort_only):
            main(["rewrite-table", "db.events", "--plan", str(plan_path),
                  *catalog_args, "--sort-order-only"])
        self.assertIn("table: Iceberg db.events", sort_only.getvalue())
        self.assertIn("sort order:", sort_only.getvalue())
        reloaded = self.catalog.load_table("db.events")
        self.assertEqual(reloaded.current_snapshot().snapshot_id, snap_before)
        plan = RewritePlan.load(plan_path)
        self.assertEqual(
            [reloaded.schema().find_field(f.source_id).name for f in reloaded.sort_order().fields],
            list(plan.sort_keys),
        )

        # Rewrite a single partition via JSON --partitions, then the rest with --update-sort-order.
        part_out = io.StringIO()
        with redirect_stdout(part_out):
            main(["rewrite-table", "db.events", "--plan", str(plan_path),
                  *catalog_args, "--partitions", '{"region": "eu west"}',
                  "--target-file-size", "512KiB", "--workers", "2"])
        self.assertIn("partitions: 1; rewritten=1 skipped=0", part_out.getvalue())
        self.assertIn("snapshot:", part_out.getvalue())

        rest_out = io.StringIO()
        with redirect_stdout(rest_out):
            main(["rewrite-table", "db.events", "--plan", str(plan_path),
                  *catalog_args, "--update-sort-order"])
        self.assertIn("partitions: 3; rewritten=2 skipped=1", rest_out.getvalue())
        self.assertIn("sort order:", rest_out.getvalue())

        reloaded = self.catalog.load_table("db.events")
        self.assertEqual(reloaded.current_snapshot().summary.operation, Operation.REPLACE)
        after = reloaded.scan().to_arrow().cast(before.schema)
        self.assertTrue(_sorted(before).equals(_sorted(after)))

        # Directory path without --iceberg-catalog is refused cleanly.
        with self.assertRaises(SystemExit) as raised, patch("sys.stderr", new_callable=io.StringIO) as err:
            main(["rewrite-table", self.table.location(), "--plan", str(plan_path)])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("--iceberg-catalog", err.getvalue())

    def test_rewrite_iceberg_replace_snapshot_and_idempotency(self):
        from pyiceberg.table.snapshots import Operation

        before = self.table.scan().to_arrow()
        plan = oparq.fit_dataset(self.table, validation_files=0)
        result = tables.rewrite_iceberg(
            self.table, plan, target_file_size="512KiB", update_sort_order=True,
        )
        self.assertEqual(len(result.partitions), 3)
        self.assertTrue(all(not item.skipped for item in result.partitions))
        self.assertIsNotNone(result.snapshot_id)

        reloaded = self.catalog.load_table("db.events")
        snap = reloaded.current_snapshot()
        self.assertEqual(snap.summary.operation, Operation.REPLACE)
        after = reloaded.scan().to_arrow().cast(before.schema)
        self.assertTrue(_sorted(before).equals(_sorted(after)))
        # Every rewritten Parquet file preserves PARQUET:field_id and is sorted by the plan.
        source = tables.from_iceberg(reloaded)
        for path in source.files:
            schema = pq.read_schema(path, filesystem=source.filesystem)
            for field in schema:
                self.assertIn(b"PARQUET:field_id", field.metadata or {})
            piece = source.logical(pq.read_table(path, filesystem=source.filesystem))
            self.assertTrue(piece.equals(tables.sort_rows(piece, plan)))
        # Sort order metadata was updated as requested.
        order = reloaded.sort_order()
        iceberg_schema = reloaded.schema()
        self.assertEqual([iceberg_schema.find_column_name(f.source_id) for f in order.fields],
                         list(plan.sort_keys))
        # Rerun skips already-sorted partitions; force=True + allow_growth=True rewrites them.
        rerun = tables.rewrite_iceberg(reloaded, plan)
        self.assertTrue(all(item.skipped and item.skip_reason == "already_sorted"
                            for item in rerun.partitions))
        forced = tables.rewrite_iceberg(reloaded, plan, partitions=[{"region": "us"}],
                                        force=True, allow_growth=True)
        self.assertEqual(len(forced.partitions), 1)
        self.assertFalse(forced.partitions[0].skipped)

    @unittest.skipUnless(HAS_DUCKDB, "duckdb is not installed")
    def test_rewrite_iceberg_duckdb_spilling_and_workers(self):
        from pyiceberg.table.snapshots import Operation

        before = self.table.scan().to_arrow()
        plan = oparq.fit_dataset(self.table, validation_files=0)
        with tempfile.TemporaryDirectory() as spill:
            result = tables.rewrite_iceberg(
                self.table, plan, target_file_size="16KiB",
                sort_backend="duckdb", memory_limit="256MB",
                temp_directory=spill, duckdb_threads=2, workers=2,
                allow_growth=True,
            )
        self.assertEqual(len(result.partitions), 3)
        self.assertTrue(all(not item.skipped for item in result.partitions))
        reloaded = self.catalog.load_table("db.events")
        self.assertEqual(reloaded.current_snapshot().summary.operation, Operation.REPLACE)
        self.assertTrue(_sorted(before).equals(_sorted(reloaded.scan().to_arrow().cast(before.schema))))

    def test_rewrite_iceberg_concurrency_and_guards(self):
        from oparq import io as oparq_io
        from pyiceberg.table import StaticTable

        plan = oparq.fit_dataset(self.table, validation_files=0)
        # StaticTable is refused.
        static = StaticTable.from_metadata(self.table.metadata_location)
        with self.assertRaisesRegex(ValueError, "catalog-backed"):
            tables.rewrite_iceberg(static, plan)

        # Active delete files are refused when on_delete_files="error", and invalid modes fail.
        with self.assertRaisesRegex(ValueError, "on_delete_files"):
            tables.rewrite_iceberg(self.table, plan, on_delete_files="invalid")
        fake_task = type("T", (), {"delete_files": {object()}, "file": None})()
        with patch.object(type(self.table.scan()), "plan_files", return_value=[fake_task]):
            with self.assertRaisesRegex(ValueError, "delete files"):
                tables.rewrite_iceberg(self.table, plan, on_delete_files="error")

        # Concurrent append is kept when rewriting one partition.
        before = self.table.scan().to_arrow().num_rows
        extra = _rows(30, 12, regions=("us",)).rename_columns(
            ["region", "user_id", "state", "url", "amount"]
        )
        extra = extra.append_column("note", pa.array(["extra"] * extra.num_rows))
        original_write = tables._write_sorted_partition
        done = []

        def concurrent_append(*args, **kwargs):
            res = original_write(*args, **kwargs)
            if not done:
                done.append(True)
                self.catalog.load_table("db.events").append(extra)
            return res

        with patch.object(tables, "_write_sorted_partition", concurrent_append):
            tables.rewrite_iceberg(self.table, plan, partitions=[{"region": "us"}])
        self.assertTrue(done)
        reloaded = self.catalog.load_table("db.events")
        self.assertEqual(reloaded.scan().to_arrow().num_rows, before + 12)

    def test_rewrite_iceberg_non_growth_guard(self):
        from pyiceberg.table.snapshots import Operation

        plan = oparq.fit_dataset(self.table, validation_files=0)
        # First rewrite shrinks the partition into 1 sorted zstd file.
        first = tables.rewrite_iceberg(
            self.table, plan, partitions=[{"region": "us"}],
        )
        self.assertFalse(first.partitions[0].skipped)
        reloaded = self.catalog.load_table("db.events")
        snap_before = reloaded.current_snapshot().snapshot_id
        data_root = Path(self.directory.name)
        live_before = {Path(p).resolve() for p in tables.from_iceberg(reloaded).files}

        # Rewriting the already-optimal single file with compression="none" grows it;
        # the non-growth guard must delete candidates and skip commit.
        guarded = tables.rewrite_iceberg(
            reloaded, plan, partitions=[{"region": "us"}],
            compression="none", compression_level=None, force=True,
        )
        self.assertEqual(len(guarded.partitions), 1)
        part = guarded.partitions[0]
        self.assertTrue(part.skipped)
        self.assertEqual(part.skip_reason, "no_size_reduction")
        self.assertEqual(part.files_removed, 0)
        self.assertEqual(part.files_added, 0)
        self.assertIsNone(part.snapshot_id)
        self.assertEqual(part.bytes_after, part.bytes_before)
        self.assertEqual(guarded.bytes_before, 0)
        self.assertEqual(guarded.bytes_after, 0)
        self.assertIsNone(guarded.snapshot_id)
        self.assertEqual(self.catalog.load_table("db.events").current_snapshot().snapshot_id,
                         snap_before)
        on_disk = {p.resolve() for p in data_root.rglob("*-oparq.parquet")}
        self.assertTrue(on_disk <= live_before)

        # Equal size (re-encoding the exact same sorted zstd file) is also guarded.
        equal = tables.rewrite_iceberg(
            reloaded, plan, partitions=[{"region": "us"}], force=True,
        )
        self.assertTrue(equal.partitions[0].skipped)
        self.assertEqual(equal.partitions[0].skip_reason, "no_size_reduction")
        self.assertEqual(self.catalog.load_table("db.events").current_snapshot().snapshot_id,
                         snap_before)

        # allow_growth=True overrides the guard and commits a REPLACE snapshot.
        allowed = tables.rewrite_iceberg(
            reloaded, plan, partitions=[{"region": "us"}],
            compression="none", compression_level=None, force=True, allow_growth=True,
        )
        self.assertEqual(len(allowed.partitions), 1)
        self.assertFalse(allowed.partitions[0].skipped)
        self.assertIsNone(allowed.partitions[0].skip_reason)
        self.assertGreater(allowed.bytes_after, allowed.bytes_before)
        after_table = self.catalog.load_table("db.events")
        self.assertNotEqual(after_table.current_snapshot().snapshot_id, snap_before)
        self.assertEqual(after_table.current_snapshot().summary.operation, Operation.REPLACE)

    def test_rewrite_iceberg_dry_run_progress_and_shard(self):
        plan = oparq.fit_dataset(self.table, validation_files=0)
        snap_before = self.table.current_snapshot().snapshot_id
        sort_order_before = self.table.sort_order().order_id
        data_root = Path(self.directory.name)

        # dry_run previews affected partitions without writing, committing, or updating sort order.
        preview_events = []
        preview = tables.rewrite_iceberg(
            self.table, plan, dry_run=True, update_sort_order=True,
            progress=lambda item, done, total: preview_events.append((item, done, total)),
        )
        self.assertTrue(preview.dry_run)
        self.assertIsNone(preview.snapshot_id)
        self.assertEqual(len(preview.partitions), 3)
        self.assertTrue(all(not p.skipped and p.skip_reason is None for p in preview.partitions))
        self.assertTrue(all(p.files_removed > 0 and p.files_added == 0 for p in preview.partitions))
        self.assertTrue(all(p.rows > 0 and p.bytes_before > 0 for p in preview.partitions))
        self.assertGreater(preview.bytes_before, 0)
        self.assertEqual([(d, t) for _, d, t in preview_events], [(1, 3), (2, 3), (3, 3)])
        reloaded = self.catalog.load_table("db.events")
        self.assertEqual(reloaded.current_snapshot().snapshot_id, snap_before)
        self.assertEqual(reloaded.sort_order().order_id, sort_order_before)
        self.assertEqual(list(data_root.rglob("*-oparq.parquet")), [])

        # Invalid shard is rejected.
        with self.assertRaises(ValueError):
            tables.rewrite_iceberg(self.table, plan, shard="2/2")
        with self.assertRaises(ValueError):
            tables.rewrite_iceberg(self.table, plan, shard="nope")

        # Shards partition the table disjointly and cover every partition.
        seen_partitions = []
        for shard_index in range(3):
            progress_events = []
            res = tables.rewrite_iceberg(
                self.catalog.load_table("db.events"), plan,
                shard=f"{shard_index}/3", workers=2,
                progress=lambda item, done, total, ev=progress_events: ev.append((item, done, total)),
            )
            self.assertEqual(res.shard, (shard_index, 3))
            self.assertFalse(res.dry_run)
            self.assertEqual(
                [(d, t) for _, d, t in progress_events],
                [(i, len(res.partitions)) for i in range(1, len(res.partitions) + 1)],
            )
            for item in res.partitions:
                self.assertFalse(item.skipped)
                seen_partitions.append(item.partition["region"])
        self.assertEqual(sorted(seen_partitions), ["ap/south", "eu west", "us"])

        # dry_run after full rewrite reports all partitions as already_sorted.
        after_preview = tables.rewrite_iceberg(
            self.catalog.load_table("db.events"), plan, dry_run=True, shard=(0, 1),
        )
        self.assertEqual(after_preview.shard, (0, 1))
        self.assertTrue(all(p.skipped and p.skip_reason == "already_sorted"
                            for p in after_preview.partitions))
        self.assertEqual(after_preview.bytes_before, 0)

    def _commit_position_deletes(self, table, data_file, positions: list[int]) -> None:
        import uuid
        from pyiceberg.manifest import (
            DataFile, DataFileContent, FileFormat, ManifestContent,
            ManifestEntry, ManifestEntryStatus, ManifestWriterV2, write_manifest_list,
        )
        from pyiceberg.table.snapshots import Operation, Snapshot, Summary
        from pyiceberg.table.update import (
            AddSnapshotUpdate, AssertRefSnapshotId, SetSnapshotRefUpdate,
        )

        class _DeleteManifestWriterV2(ManifestWriterV2):
            def content(self) -> ManifestContent:
                return ManifestContent.DELETES

            @property
            def _meta(self) -> dict[str, str]:
                return {**super()._meta, "content": "deletes"}

        warehouse = Path(self.directory.name)
        del_schema = pa.schema([
            pa.field("file_path", pa.string(), nullable=False, metadata={b"PARQUET:field_id": b"2147483546"}),
            pa.field("pos", pa.int64(), nullable=False, metadata={b"PARQUET:field_id": b"2147483545"}),
        ])
        del_table = pa.table({
            "file_path": pa.array([data_file.file_path] * len(positions), pa.string()),
            "pos": pa.array(positions, pa.int64()),
        }, schema=del_schema)
        del_path = warehouse / "db" / "events" / "data" / f"pos-del-{uuid.uuid4().hex}.parquet"
        del_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(del_table, del_path)
        del_df = DataFile.from_args(
            content=DataFileContent.POSITION_DELETES,
            file_path=f"file://{del_path}",
            file_format=FileFormat.PARQUET,
            partition=data_file.partition,
            record_count=len(positions),
            file_size_in_bytes=del_path.stat().st_size,
            spec_id=data_file.spec_id,
        )
        snap_id = table.metadata.new_snapshot_id()
        seq = table.metadata.next_sequence_number()
        parent = table.current_snapshot()
        m_uri = f"file://{warehouse}/db/events/metadata/del-m-{uuid.uuid4().hex}.avro"
        with _DeleteManifestWriterV2(
            spec=table.spec(),
            schema=table.schema(),
            output_file=table.io.new_output(m_uri),
            snapshot_id=snap_id,
            avro_compression="deflate",
        ) as writer:
            writer.add_entry(ManifestEntry.from_args(
                status=ManifestEntryStatus.ADDED,
                snapshot_id=snap_id,
                sequence_number=seq,
                file_sequence_number=seq,
                data_file=del_df,
            ))
        del_manifest = writer.to_manifest_file()
        ml_uri = f"file://{warehouse}/db/events/metadata/snap-{snap_id}.avro"
        with write_manifest_list(
            format_version=table.metadata.format_version,
            output_file=table.io.new_output(ml_uri),
            snapshot_id=snap_id,
            parent_snapshot_id=parent.snapshot_id,
            sequence_number=seq,
            avro_compression="deflate",
        ) as ml_writer:
            ml_writer.add_manifests(parent.manifests(table.io) + [del_manifest])
        new_snap = Snapshot(
            snapshot_id=snap_id,
            parent_snapshot_id=parent.snapshot_id,
            sequence_number=seq,
            manifest_list=ml_uri,
            summary=Summary(Operation.DELETE),
            schema_id=table.metadata.current_schema_id,
        )
        self.catalog.commit_table(
            table,
            [AssertRefSnapshotId(ref="main", snapshot_id=parent.snapshot_id)],
            [
                AddSnapshotUpdate(snapshot=new_snap),
                SetSnapshotRefUpdate(ref_name="main", snapshot_id=snap_id, type="branch"),
            ],
        )

    def test_rewrite_iceberg_delete_files_skip_and_apply(self):
        from pyiceberg.manifest import DataFileContent
        from pyiceberg.table.snapshots import Operation

        plan = oparq.fit_dataset(self.table, validation_files=0)
        us_tasks = [t for t in self.table.scan().plan_files() if t.file.partition[0] == "us"]
        self.assertTrue(us_tasks)
        # Delete the first 10 rows of one data file in the 'us' partition.
        self._commit_position_deletes(self.table, us_tasks[0].file, list(range(10)))
        tbl = self.catalog.load_table("db.events")
        before = tbl.scan().to_arrow()

        # Default (on_delete_files="skip"): skips only 'us', rewrites 'ap/south' and 'eu west'.
        skipped = tables.rewrite_iceberg(tbl, plan)
        by_region = {item.partition["region"]: item for item in skipped.partitions}
        self.assertTrue(by_region["us"].skipped)
        self.assertEqual(by_region["us"].skip_reason, "delete_files")
        self.assertFalse(by_region["eu west"].skipped)
        self.assertFalse(by_region["ap/south"].skipped)
        reloaded = self.catalog.load_table("db.events")
        self.assertEqual(reloaded.current_snapshot().summary.operation, Operation.REPLACE)
        self.assertTrue(_sorted(before).equals(_sorted(reloaded.scan().to_arrow().cast(before.schema))))

        # on_delete_files="error" refuses when targeting 'us', succeeds on clean 'eu west'.
        with self.assertRaisesRegex(ValueError, "delete files"):
            tables.rewrite_iceberg(reloaded, plan, partitions=[{"region": "us"}], on_delete_files="error")
        clean_only = tables.rewrite_iceberg(
            reloaded, plan, partitions=[{"region": "eu west"}], on_delete_files="error",
        )
        self.assertTrue(clean_only.partitions[0].skipped)
        self.assertEqual(clean_only.partitions[0].skip_reason, "already_sorted")

        # on_delete_files="apply": rewrites 'us' through PyIceberg's delete-applying scan.
        applied = tables.rewrite_iceberg(reloaded, plan, on_delete_files="apply")
        by_region_after = {item.partition["region"]: item for item in applied.partitions}
        self.assertFalse(by_region_after["us"].skipped)
        self.assertTrue(by_region_after["eu west"].skipped)
        self.assertTrue(by_region_after["ap/south"].skipped)
        reloaded2 = self.catalog.load_table("db.events")
        self.assertEqual(reloaded2.current_snapshot().summary.operation, Operation.REPLACE)
        after = reloaded2.scan().to_arrow().cast(before.schema)
        self.assertTrue(_sorted(before).equals(_sorted(after)))
        # 'us' now has no active delete files matching its new data file and is sorted.
        us_tasks_after = [t for t in reloaded2.scan().plan_files() if t.file.partition[0] == "us"]
        self.assertEqual(len(us_tasks_after), 1)
        self.assertEqual(len(us_tasks_after[0].delete_files), 0)

        # Equality delete files are skipped even under on_delete_files="apply".
        real_tasks = list(reloaded2.scan().plan_files())
        eq_del = type("EqDel", (), {
            "content": DataFileContent.EQUALITY_DELETES,
            "file_path": "file:///fake-eq-del.parquet",
        })()
        patched_tasks = [
            type("Task", (), {
                "file": t.file,
                "delete_files": {eq_del} if t.file.partition[0] == "us" else set(),
            })()
            for t in real_tasks
        ]
        with patch.object(type(reloaded2.scan()), "plan_files", return_value=patched_tasks):
            eq_res = tables.rewrite_iceberg(reloaded2, plan, on_delete_files="apply", force=True)
        eq_by_region = {item.partition["region"]: item for item in eq_res.partitions}
        self.assertTrue(eq_by_region["us"].skipped)
        self.assertEqual(eq_by_region["us"].skip_reason, "equality_delete_files")

    def test_rewrite_iceberg_concurrent_delete_aborts_partition(self):
        plan = oparq.fit_dataset(self.table, validation_files=0)
        us_tasks = [t for t in self.table.scan().plan_files() if t.file.partition[0] == "us"]
        original_write = tables._write_sorted_partition
        done = []

        def concurrent_delete(*args, **kwargs):
            res = original_write(*args, **kwargs)
            if not done:
                done.append(True)
                self._commit_position_deletes(
                    self.catalog.load_table("db.events"), us_tasks[0].file, [0, 1],
                )
            return res

        with patch.object(tables, "_write_sorted_partition", concurrent_delete):
            with self.assertRaisesRegex(RuntimeError, "gained delete files"):
                tables.rewrite_iceberg(self.table, plan, partitions=[{"region": "us"}])
        self.assertTrue(done)


    def test_rewrite_iceberg_rolling_writer_cap_and_indexes(self):
        from oparq.storage import REBUILDS_BLOOM_FILTERS

        plan = oparq.fit_dataset(self.table, validation_files=0)
        with self.assertRaisesRegex(ValueError, "max_file_size"):
            tables.rewrite_iceberg(
                self.table, plan, target_file_size="32KiB", max_file_size="16KiB",
            )

        # Inject page indexes (and bloom filter on renamed column `account` <- `user_id`)
        # into one partition's existing data files before rewriting.
        us_files = [
            Path(t.file.file_path.removeprefix("file://"))
            for t in self.table.scan().plan_files()
            if t.file.partition[0] == "us"
        ]
        writer_opts = {"compression": "zstd", "compression_level": 1, "write_page_index": True}
        for path in us_files:
            raw = pq.read_table(path)
            opts = dict(writer_opts)
            if REBUILDS_BLOOM_FILTERS:
                col_name = "status" if "status" in raw.column_names else "state"
                opts["bloom_filter_options"] = {col_name: {"ndv": 64, "fpp": 0.01}}
            pq.write_table(raw, path, row_group_size=400, **opts)

        res = tables.rewrite_iceberg(
            self.table, plan,
            partitions=[{"region": "us"}],
            sort_backend="duckdb" if HAS_DUCKDB else "arrow",
            memory_limit="256MB",
            target_file_size="10KiB", max_file_size="16KiB",
            row_group_size=400, allow_growth=True,
        )
        self.assertEqual(len(res.partitions), 1)
        self.assertFalse(res.partitions[0].skipped)
        self.assertGreaterEqual(res.partitions[0].files_added, 2)

        reloaded = self.catalog.load_table("db.events")
        new_us = [
            Path(t.file.file_path.removeprefix("file://"))
            for t in reloaded.scan().plan_files()
            if t.file.partition[0] == "us"
        ]
        for path in new_us:
            self.assertLessEqual(path.stat().st_size, 16 * 1024)
            meta = pq.read_metadata(path)
            cols = [meta.row_group(0).column(i) for i in range(meta.row_group(0).num_columns)]
            self.assertTrue(any(
                getattr(c, "has_column_index", False) or getattr(c, "has_offset_index", False)
                for c in cols
            ))
            if REBUILDS_BLOOM_FILTERS:
                state_col = next(c for c in cols if c.path_in_schema == "state")
                self.assertIsNotNone(state_col.bloom_filter_offset)

    def test_rewrite_iceberg_workers_zero_and_memory_budget(self):
        plan = oparq.fit_dataset(self.table, validation_files=0)
        with self.assertRaisesRegex(ValueError, "workers"):
            tables.rewrite_iceberg(self.table, plan, workers=-1)
        with self.assertRaisesRegex(ValueError, "invalid size"):
            tables.rewrite_iceberg(self.table, plan, memory_budget="bogus")

        observed = []
        orig_run_tasks = tables.run_tasks

        def spy_run_tasks(tasks, *, workers, budget, **kwargs):
            observed.append((workers, budget))
            return orig_run_tasks(tasks, workers=workers, budget=budget, **kwargs)

        with patch.object(tables, "run_tasks", spy_run_tasks):
            res = tables.rewrite_iceberg(
                self.table, plan, workers=0, memory_budget="512MiB",
            )
        self.assertEqual(len(res.partitions), 3)
        self.assertTrue(all(not item.skipped for item in res.partitions))
        if (os.cpu_count() or 1) > 1:
            self.assertEqual(len(observed), 1)
            self.assertEqual(observed[0][1], 512 * 1024 * 1024)

    def test_rewrite_iceberg_commit_validation_scoped_to_partition(self):
        from pyiceberg.manifest import ManifestFile
        from pyiceberg.partitioning import PartitionField, PartitionSpec
        from pyiceberg.schema import Schema
        from pyiceberg.transforms import DayTransform, IdentityTransform
        from pyiceberg.types import DateType, DoubleType, LongType, NestedField, StringType

        schema = Schema(
            NestedField(1, "region", StringType()),
            NestedField(2, "user_id", LongType()),
            NestedField(3, "status", StringType()),
            NestedField(4, "url", StringType()),
            NestedField(5, "amount", DoubleType()),
        )
        spec = PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "region"))
        tbl = self.catalog.create_table(
            "db.scoped", schema=schema, partition_spec=spec,
            properties={"write.parquet.compression-level": "1"},
        )
        # Append each region in separate commits so each region has its own ManifestFile.
        for seed, region in enumerate(("us", "eu", "ap")):
            for sub in range(2):
                tbl.append(_rows(seed * 10 + sub, 400, regions=(region,)))

        plan = oparq.fit_dataset(tbl, validation_files=0)
        snap = tbl.current_snapshot()
        all_manifests = snap.manifests(tbl.io)
        # Identify manifests that only hold 'eu' or 'ap' data.
        non_us_manifests = set()
        for m in all_manifests:
            entries = m.fetch_manifest_entry(tbl.io, discard_deleted=True)
            regions = {e.data_file.partition[0] for e in entries}
            if "us" not in regions:
                non_us_manifests.add(m.manifest_path)
        self.assertGreaterEqual(len(non_us_manifests), 2)

        # Spy on ManifestFile.fetch_manifest_entry AFTER the initial scan (during commit).
        opened_during_commit = []
        orig_fetch = ManifestFile.fetch_manifest_entry
        in_commit = [False]
        orig_write = tables._write_sorted_partition

        def track_write(*args, **kwargs):
            res = orig_write(*args, **kwargs)
            in_commit[0] = True
            return res

        def spy_fetch(manifest_self, *args, **kwargs):
            if in_commit[0]:
                opened_during_commit.append(manifest_self.manifest_path)
            return orig_fetch(manifest_self, *args, **kwargs)

        with patch.object(tables, "_write_sorted_partition", track_write),              patch.object(ManifestFile, "fetch_manifest_entry", spy_fetch):
            res = tables.rewrite_iceberg(tbl, plan, partitions=[{"region": "us"}])
        self.assertTrue(in_commit[0])
        self.assertFalse(res.partitions[0].skipped)
        self.assertTrue(opened_during_commit)
        self.assertEqual(set(opened_during_commit) & non_us_manifests, set())

        # Also verify non-identity DayTransform partition scoping.
        day_schema = Schema(
            NestedField(1, "day", DateType()),
            NestedField(2, "user_id", LongType()),
            NestedField(3, "status", StringType()),
            NestedField(4, "url", StringType()),
            NestedField(5, "amount", DoubleType()),
        )
        day_spec = PartitionSpec(PartitionField(1, 1000, DayTransform(), "event_day"))
        dtbl = self.catalog.create_table(
            "db.scoped_day", schema=day_schema, partition_spec=day_spec,
            properties={"write.parquet.compression-level": "1"},
        )
        from pyiceberg.io.pyarrow import schema_to_pyarrow
        from pyiceberg.typedef import Record

        day_arrow_schema = schema_to_pyarrow(dtbl.schema(), include_field_ids=True)
        days = (datetime.date(2026, 1, 1), datetime.date(2026, 1, 2), datetime.date(2026, 1, 3))
        for seed, d in enumerate(days):
            day_int = (d - datetime.date(1970, 1, 1)).days
            for sub in range(2):
                base = _rows(seed * 10 + sub, 300, regions=("us",))
                batch = pa.table({
                    "day": pa.array([d] * base.num_rows, type=pa.date32()),
                    "user_id": base["user_id"],
                    "status": base["status"],
                    "url": base["url"],
                    "amount": base["amount"],
                }, schema=day_arrow_schema)
                fp = Path(dtbl.location().removeprefix("file://")) / "data" / f"day-{seed}-{sub}.parquet"
                fp.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(batch, fp, compression="zstd", compression_level=1)
                df = tables._iceberg_data_file(
                    dtbl.io, dtbl.metadata, fp.as_uri(),
                    spec_id=dtbl.spec().spec_id, partition_record=Record(day_int),
                )
                with dtbl.transaction() as tx:
                    with tx.update_snapshot().fast_append() as appender:
                        appender.append_data_file(df)
        dplan = oparq.fit_dataset(dtbl, validation_files=0)
        before_d = dtbl.scan().to_arrow()
        day0_int = (days[0] - datetime.date(1970, 1, 1)).days
        non_day0 = {
            m.manifest_path
            for m in dtbl.current_snapshot().manifests(dtbl.io)
            if day0_int not in {e.data_file.partition[0] for e in m.fetch_manifest_entry(dtbl.io, discard_deleted=True)}
        }
        self.assertGreaterEqual(len(non_day0), 2)
        opened_day = []
        in_commit_d = [False]

        def track_write_d(*args, **kwargs):
            res = orig_write(*args, **kwargs)
            in_commit_d[0] = True
            return res

        def spy_fetch_d(manifest_self, *args, **kwargs):
            if in_commit_d[0]:
                opened_day.append(manifest_self.manifest_path)
            return orig_fetch(manifest_self, *args, **kwargs)

        with patch.object(tables, "_write_sorted_partition", track_write_d), \
             patch.object(ManifestFile, "fetch_manifest_entry", spy_fetch_d):
            dres = tables.rewrite_iceberg(
                dtbl, dplan, partitions=[{"event_day": "2026-01-01"}], allow_growth=True,
            )
        self.assertTrue(in_commit_d[0])
        self.assertEqual(len(dres.partitions), 1)
        self.assertFalse(dres.partitions[0].skipped)
        self.assertEqual(set(opened_day) & non_day0, set())
        after_d = self.catalog.load_table("db.scoped_day").scan().to_arrow().cast(before_d.schema)
        self.assertTrue(_sorted(before_d).equals(_sorted(after_d)))

    def test_rewrite_iceberg_partition_evolution(self):
        from pyiceberg.schema import Schema
        from pyiceberg.table.snapshots import Operation
        from pyiceberg.types import DoubleType, IntegerType, NestedField, StringType

        schema = Schema(
            NestedField(1, "region", StringType()),
            NestedField(2, "bucket", IntegerType()),
            NestedField(3, "status", StringType()),
            NestedField(4, "payload", StringType()),
            NestedField(5, "amount", DoubleType()),
        )
        tbl = self.catalog.create_table(
            "db.evolved", schema=schema,
            properties={"write.parquet.compression-level": "1"},
        )

        def make_batch(seed: int, n: int = 800) -> pa.Table:
            rng = random.Random(seed)
            return pa.table({
                "region": pa.array([rng.choice(["us", "eu"]) for _ in range(n)], pa.string()),
                "bucket": pa.array([rng.choice([1, 2]) for _ in range(n)], pa.int32()),
                "status": pa.array([rng.choice(["ok", "fail", "retry"]) for _ in range(n)], pa.string()),
                "payload": pa.array(["p" * 40 + rng.choice(["a", "b"]) for _ in range(n)], pa.string()),
                "amount": pa.array([rng.random() for _ in range(n)], pa.float64()),
            })

        # spec_id=0 (unpartitioned)
        tbl.append(make_batch(1))
        # evolve to spec_id=1 (partitioned by region)
        with tbl.update_spec() as update:
            update.add_identity("region")
        tbl = self.catalog.load_table("db.evolved")
        tbl.append(make_batch(2))
        # evolve to spec_id=2 (partitioned by region, bucket)
        with tbl.update_spec() as update:
            update.add_identity("bucket")
        tbl = self.catalog.load_table("db.evolved")
        tbl.append(make_batch(3))

        before = tbl.scan().to_arrow()
        spec_ids_before = {task.file.spec_id for task in tbl.scan().plan_files()}
        self.assertEqual(spec_ids_before, {0, 1, 2})

        plan = RewritePlan(
            algorithm="weighted", sort_keys=("status", "payload"), prefix_keys=(),
            column_types=tuple((f.name, str(f.type)) for f in before.schema),
            compression="zstd", compression_level=1,
            null_placement="at_end",
            sampled_rows=before.num_rows, value_order="natural",
        )
        result = tables.rewrite_iceberg(tbl, plan, allow_growth=True)
        # 1 unpartitioned (spec 0) + 2 region partitions (spec 1) + 4 (region, bucket) partitions (spec 2)
        self.assertEqual(len(result.partitions), 7)
        self.assertTrue(all(not item.skipped for item in result.partitions))

        reloaded = self.catalog.load_table("db.evolved")
        self.assertEqual(reloaded.current_snapshot().summary.operation, Operation.REPLACE)
        after = reloaded.scan().to_arrow().cast(before.schema)
        self.assertTrue(_sorted(before).equals(_sorted(after)))
        spec_ids_after = {task.file.spec_id for task in reloaded.scan().plan_files()}
        self.assertEqual(spec_ids_after, {0, 1, 2})

        # Filtered scans across evolved specs preserve every matching row.
        us_before = before.filter(pa.compute.equal(before["region"], "us"))
        us_after = reloaded.scan(row_filter="region == 'us'").to_arrow().cast(before.schema)
        self.assertTrue(_sorted(us_before).equals(_sorted(us_after)))

        # Rerun skips every partition across all three specs.
        rerun = tables.rewrite_iceberg(reloaded, plan)
        self.assertEqual(len(rerun.partitions), 7)
        self.assertTrue(all(item.skipped and item.skip_reason == "already_sorted"
                            for item in rerun.partitions))

    def test_rewrite_iceberg_partition_coercion_and_cli_flags(self):
        import datetime
        from decimal import Decimal
        import uuid
        from pyiceberg.partitioning import PartitionField, PartitionSpec
        from pyiceberg.schema import Schema
        from pyiceberg.transforms import IdentityTransform
        from pyiceberg.types import (
            BooleanType, DateType, DecimalType, IntegerType, NestedField, StringType, UUIDType,
        )

        u1 = uuid.UUID("11111111-2222-3333-4444-555555555555")
        u2 = uuid.UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
        schema = Schema(
            NestedField(1, "bucket", IntegerType()),
            NestedField(2, "active", BooleanType()),
            NestedField(3, "day", DateType()),
            NestedField(4, "rate", DecimalType(6, 2)),
            NestedField(5, "uid", UUIDType()),
            NestedField(6, "status", StringType()),
            NestedField(7, "payload", StringType()),
        )
        spec = PartitionSpec(
            PartitionField(1, 1000, IdentityTransform(), "bucket"),
            PartitionField(2, 1001, IdentityTransform(), "active"),
            PartitionField(3, 1002, IdentityTransform(), "day"),
            PartitionField(4, 1003, IdentityTransform(), "rate"),
            PartitionField(5, 1004, IdentityTransform(), "uid"),
        )
        tbl = self.catalog.create_table(
            "db.typed_parts", schema=schema, partition_spec=spec,
            properties={"write.parquet.compression-level": "1"},
        )
        rng = random.Random(7)
        n = 400
        rows = pa.table({
            "bucket": pa.array([1 if i < n // 2 else 2 for i in range(n)], pa.int32()),
            "active": pa.array([True if i < n // 2 else False for i in range(n)], pa.bool_()),
            "day": pa.array(
                [datetime.date(2026, 3, 15) if i < n // 2 else datetime.date(2026, 3, 16) for i in range(n)],
                pa.date32(),
            ),
            "rate": pa.array(
                [Decimal("12.50") if i < n // 2 else Decimal("99.00") for i in range(n)],
                pa.decimal128(6, 2),
            ),
            "uid": pa.array([u1.bytes if i < n // 2 else u2.bytes for i in range(n)], pa.binary(16)),
            "status": pa.array([rng.choice(["ok", "fail", "retry"]) for _ in range(n)], pa.string()),
            "payload": pa.array(["x" * 40 + rng.choice(["a", "b"]) for _ in range(n)], pa.string()),
        })
        tbl.append(rows)

        warehouse = Path(self.directory.name)
        plan_path = warehouse / "typed-plan.json"
        plan = RewritePlan(
            algorithm="weighted", sort_keys=("status", "payload"), prefix_keys=(),
            column_types=tuple((f.name, str(f.type)) for f in rows.schema),
            compression="zstd", compression_level=1,
            null_placement="at_end",
            sampled_rows=n, value_order="natural",
        )
        plan.save(plan_path)
        catalog_args = [
            "--iceberg-catalog", "local",
            "--catalog-property", f"uri=sqlite:///{warehouse}/catalog.db",
            "--catalog-property", f"warehouse={warehouse.as_uri()}",
        ]

        # CLI KEY=VALUE string filters coerce int, bool, ISO date, decimal, and UUID.
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), patch("sys.stderr", err):
            main([
                "rewrite-table", "db.typed_parts", "--plan", str(plan_path), *catalog_args,
                "--partitions", f"bucket=1,active=true,day=2026-03-15,rate=12.5,uid={u1}",
                "--allow-growth", "--progress",
            ])
        self.assertIn("partitions: 1; rewritten=1 skipped=0", out.getvalue())
        self.assertIn("rewritten", err.getvalue())

        # Invalid non-integer partition value raises ValueError instead of silently matching 0.
        with self.assertRaisesRegex(ValueError, "invalid integer value"):
            tables.rewrite_iceberg(
                self.catalog.load_table("db.typed_parts"), plan,
                partitions=[{"bucket": "not-a-number"}],
            )

        # Python API also accepts native datetime.date and string filters.
        res = tables.rewrite_iceberg(
            self.catalog.load_table("db.typed_parts"), plan,
            partitions=[{"day": datetime.date(2026, 3, 16), "bucket": "2"}],
            allow_growth=True,
        )
        self.assertEqual(len(res.partitions), 1)
        self.assertFalse(res.partitions[0].skipped)

    def test_rewrite_iceberg_delete_compaction_unblocked_under_default_allow_growth(self):
        warehouse = Path(self.directory.name)
        plan_path = warehouse / "del-plan.json"
        plan = oparq.fit_dataset(self.table, validation_files=0)
        plan.save(plan_path)
        catalog_args = [
            "--iceberg-catalog", "local",
            "--catalog-property", f"uri=sqlite:///{warehouse}/catalog.db",
            "--catalog-property", f"warehouse={warehouse.as_uri()}",
        ]

        # First rewrite so 'us' is already optimally sorted and compressed.
        tables.rewrite_iceberg(self.table, plan, partitions=[{"region": "us"}])
        tbl = self.catalog.load_table("db.events")
        us_tasks = [t for t in tbl.scan().plan_files() if t.file.partition[0] == "us"]
        self.assertEqual(len(us_tasks), 1)
        # Delete a single row: rewriting an already-sorted file with 1 fewer row can
        # produce a file >= the old data file's byte size (non-growth guard must NOT skip).
        self._commit_position_deletes(tbl, us_tasks[0].file, [0])

        # Exercise via CLI --on-delete-files skip, then --on-delete-files apply (default allow_growth=False).
        skip_out = io.StringIO()
        with redirect_stdout(skip_out):
            main(["rewrite-table", "db.events", "--plan", str(plan_path), *catalog_args,
                  "--partitions", "region=us", "--on-delete-files", "skip"])
        self.assertIn("skipped=1 (delete_files=1)", skip_out.getvalue())

        # Dry-run with --update-sort-order must not print sort order or mutate snapshot.
        snap_before = self.catalog.load_table("db.events").current_snapshot().snapshot_id
        dry_out = io.StringIO()
        with redirect_stdout(dry_out):
            main(["rewrite-table", "db.events", "--plan", str(plan_path), *catalog_args,
                  "--partitions", "region=us", "--on-delete-files", "apply",
                  "--dry-run", "--update-sort-order"])
        self.assertIn("(dry run); candidates=1 skipped=0", dry_out.getvalue())
        self.assertNotIn("sort order:", dry_out.getvalue())
        self.assertEqual(self.catalog.load_table("db.events").current_snapshot().snapshot_id, snap_before)

        # Force output to be slightly larger than before to guarantee the non-growth
        # guard would have blocked if it weren't bypassed for delete compaction.
        apply_out = io.StringIO()
        with redirect_stdout(apply_out):
            main(["rewrite-table", "db.events", "--plan", str(plan_path), *catalog_args,
                  "--partitions", "region=us", "--on-delete-files", "apply",
                  "--compression", "snappy"])
        self.assertIn("partitions: 1; rewritten=1 skipped=0", apply_out.getvalue())
        reloaded = self.catalog.load_table("db.events")
        us_after = [t for t in reloaded.scan().plan_files() if t.file.partition[0] == "us"]
        self.assertEqual(len(us_after), 1)
        self.assertEqual(len(us_after[0].delete_files), 0)


class HudiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name) / "events_hudi"
        hoodie = self.root / ".hoodie"
        hoodie.mkdir(parents=True)
        (hoodie / "hoodie.properties").write_text(
            "hoodie.table.name=events_hudi\n"
            "hoodie.table.type=COPY_ON_WRITE\n"
            "hoodie.table.partition.fields=region\n",
            encoding="utf-8",
        )

        def write_hudi_file(rel_path: str, table: pa.Table) -> int:
            # Include _hoodie_* metadata columns as real Hudi Parquet files do.
            n = table.num_rows
            with_meta = table.append_column(
                "_hoodie_commit_time", pa.array(["20260101000000"] * n)
            ).append_column(
                "_hoodie_record_key", pa.array([f"k-{i}" for i in range(n)])
            )
            full = self.root / rel_path
            full.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(with_meta, full, compression="zstd")
            return full.stat().st_size

        # Commit 1: two partitions
        p1 = "region=us/fg1_20260101000000.parquet"
        p2 = "region=eu/fg2_20260101000000.parquet"
        s1 = write_hudi_file(p1, _rows(1, 1200, regions=("us",)))
        s2 = write_hudi_file(p2, _rows(2, 1200, regions=("eu",)))
        (hoodie / "20260101000000.commit").write_text(json.dumps({
            "partitionToWriteStats": {
                "region=us": [{"fileId": "fg1", "path": p1, "fileSizeInBytes": s1}],
                "region=eu": [{"fileId": "fg2", "path": p2, "fileSizeInBytes": s2}],
            }
        }), encoding="utf-8")

        # Commit 2: rolled-back commit (must NOT be sampled!)
        p_bad = "region=us/fg_bad_20260101000100.parquet"
        s_bad = write_hudi_file(p_bad, _rows(99, 500, regions=("us",)))
        (hoodie / "20260101000100.commit").write_text(json.dumps({
            "partitionToWriteStats": {
                "region=us": [{"fileId": "fg_bad", "path": p_bad, "fileSizeInBytes": s_bad}],
            }
        }), encoding="utf-8")
        (hoodie / "20260101000130.rollback").write_text(json.dumps({
            "commitsRollback": ["20260101000100"],
        }), encoding="utf-8")

        # Commit 3: replacecommit replaces fg1 with fg3
        p3 = "region=us/fg3_20260101000200.parquet"
        s3 = write_hudi_file(p3, _rows(3, 1200, regions=("us",)))
        (hoodie / "20260101000200.replacecommit").write_text(json.dumps({
            "partitionToReplaceFileIds": {"region=us": ["fg1"]},
            "partitionToWriteStats": {
                "region=us": [{"fileId": "fg3", "path": p3, "fileSizeInBytes": s3}],
            }
        }), encoding="utf-8")

        # Orphan unreferenced file (must NOT be sampled!)
        write_hudi_file("region=us/orphan.parquet", _rows(44, 300, regions=("us",)))

    def tearDown(self):
        self.directory.cleanup()

    def test_from_hudi_fit_and_commands(self):
        source = tables.from_hudi(self.root)
        self.assertEqual(source.format, "hudi")
        self.assertEqual(source.identifier, "events_hudi")
        self.assertEqual(source.snapshot, 20260101000200)
        self.assertEqual(source.partition_columns, ("region",))
        basenames = sorted(Path(p).name for p in source.files)
        self.assertEqual(basenames, ["fg2_20260101000000.parquet", "fg3_20260101000200.parquet"])

        plan = oparq.fit_dataset(self.root, compression="zstd", compression_level=1, validation_files=0)
        self.assertEqual(plan.table["format"], "hudi")
        self.assertEqual(plan.table["files"], 2)
        self.assertNotIn("region", plan.sort_keys)
        self.assertTrue(all(not k.startswith("_hoodie_") for k in plan.sort_keys))
        self.assertTrue(all(not k.startswith("_hoodie_") for k, _ in plan.column_types))

        # Partition subset fitting
        subset = oparq.fit_dataset(self.root / "region=us", compression="zstd", compression_level=1,
                                   validation_files=0)
        self.assertEqual(subset.table["files"], 1)
        self.assertEqual(subset.table["table_files"], 2)

        # Commands & SQL
        sql = tables.hudi_clustering_sql(plan, predicate="region = 'us'")
        self.assertIn("CALL run_clustering(", sql)
        self.assertIn("table => 'events_hudi'", sql)
        self.assertIn("predicate => 'region = \\'us\\''", sql)
        opts = tables.hudi_clustering_options(plan)
        self.assertEqual(opts["hoodie.clustering.plan.strategy.sort.columns"],
                         ",".join(plan.sort_keys))
        cmds = tables.table_commands(plan)
        self.assertTrue(any("CALL run_clustering(" in cmd for cmd in cmds.values()))


    def _encode_avro_ocf(self, schema: dict, records: list[dict], *, codec: str = "null") -> bytes:
        import struct
        import zlib

        def zigzag(n: int) -> bytes:
            u = (n << 1) ^ (n >> 63)
            out = bytearray()
            while True:
                b = u & 0x7F
                u >>= 7
                if u:
                    out.append(b | 0x80)
                else:
                    out.append(b)
                    return bytes(out)

        def enc_bytes(data: bytes) -> bytes:
            return zigzag(len(data)) + data

        def enc_str(text: str) -> bytes:
            return enc_bytes(text.encode("utf-8"))

        def enc_datum(node, value) -> bytes:
            if isinstance(node, list):
                if value is None:
                    return zigzag(node.index("null"))
                for idx, branch in enumerate(node):
                    if branch != "null":
                        return zigzag(idx) + enc_datum(branch, value)
            if isinstance(node, str):
                if node == "null":
                    return b""
                if node == "string":
                    return enc_str(value)
                if node in ("int", "long"):
                    return zigzag(value)
                if node == "boolean":
                    return b"\x01" if value else b"\x00"
            if isinstance(node, dict):
                kind = node["type"]
                if kind == "record":
                    return b"".join(enc_datum(f["type"], value[f["name"]]) for f in node["fields"])
                if kind == "array":
                    if not value:
                        return zigzag(0)
                    return zigzag(len(value)) + b"".join(enc_datum(node["items"], v) for v in value) + zigzag(0)
                if kind == "map":
                    if not value:
                        return zigzag(0)
                    return zigzag(len(value)) + b"".join(
                        enc_str(k) + enc_datum(node["values"], v) for k, v in value.items()
                    ) + zigzag(0)
            raise AssertionError(f"unsupported test Avro node: {node}")

        sync = b"0123456789abcdef"
        meta = {
            "avro.schema": json.dumps(schema).encode("utf-8"),
            "avro.codec": codec.encode("utf-8"),
        }
        header = (
            b"Obj\x01"
            + zigzag(len(meta))
            + b"".join(enc_str(k) + enc_bytes(v) for k, v in meta.items())
            + zigzag(0)
            + sync
        )
        body = b"".join(enc_datum(schema, rec) for rec in records)
        if codec == "deflate":
            comp = zlib.compressobj(level=6, wbits=-zlib.MAX_WBITS)
            block = comp.compress(body) + comp.flush()
        else:
            block = body
        return header + zigzag(len(records)) + zigzag(len(block)) + block + sync

    def test_from_hudi_avro_rollback_and_fail_loudly(self):
        schema = {
            "type": "record",
            "name": "HoodieRollbackMetadata",
            "namespace": "org.apache.hudi.avro.model",
            "fields": [
                {"name": "startRollbackTime", "type": "string"},
                {"name": "totalFilesDeleted", "type": "int"},
                {"name": "commitsRollback", "type": {"type": "array", "items": "string"}},
                {
                    "name": "instantsRollback",
                    "type": ["null", {
                        "type": "array",
                        "items": {
                            "type": "record",
                            "name": "HoodieInstantInfo",
                            "fields": [
                                {"name": "commitTime", "type": "string"},
                                {"name": "action", "type": "string"},
                            ],
                        },
                    }],
                },
            ],
        }
        hoodie = self.root / ".hoodie"
        # Replace the JSON rollback with Avro OCF (null codec) and add a second deflate rollback.
        (hoodie / "20260101000130.rollback").write_bytes(
            self._encode_avro_ocf(
                schema,
                [{
                    "startRollbackTime": "20260101000130",
                    "totalFilesDeleted": 1,
                    "commitsRollback": ["20260101000100"],
                    "instantsRollback": None,
                }],
                codec="null",
            )
        )
        p_bad2 = "region=eu/fg_bad2_20260101000250.parquet"
        bad2_tbl = _rows(88, 300, regions=("eu",))
        full_bad2 = self.root / p_bad2
        full_bad2.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(bad2_tbl, full_bad2, compression="zstd")
        (hoodie / "20260101000250.commit").write_text(json.dumps({
            "partitionToWriteStats": {
                "region=eu": [{"fileId": "fg_bad2", "path": p_bad2,
                               "fileSizeInBytes": full_bad2.stat().st_size}],
            }
        }), encoding="utf-8")
        (hoodie / "20260101000260.rollback").write_bytes(
            self._encode_avro_ocf(
                schema,
                [{
                    "startRollbackTime": "20260101000260",
                    "totalFilesDeleted": 1,
                    "commitsRollback": [],
                    "instantsRollback": [{"commitTime": "20260101000250", "action": "commit"}],
                }],
                codec="deflate",
            )
        )

        source = tables.from_hudi(self.root)
        basenames = sorted(Path(p).name for p in source.files)
        self.assertEqual(basenames, ["fg2_20260101000000.parquet", "fg3_20260101000200.parquet"])

        # Unsupported Avro codec fails loudly instead of silently leaking rolled-back files.
        (hoodie / "20260101000260.rollback").write_bytes(
            self._encode_avro_ocf(
                schema,
                [{
                    "startRollbackTime": "20260101000260",
                    "totalFilesDeleted": 1,
                    "commitsRollback": ["20260101000250"],
                    "instantsRollback": None,
                }],
                codec="snappy",
            )
        )
        with patch.dict("sys.modules", {"fastavro": None}):
            with self.assertRaisesRegex(ValueError, "snappy|fastavro"):
                tables.from_hudi(self.root)

        # Corrupt binary .rollback also fails loudly.
        (hoodie / "20260101000260.rollback").write_bytes(b"\xff\xfe\xfdcorrupt-rollback")
        with self.assertRaisesRegex(ValueError, "cannot decode Hudi rollback"):
            tables.from_hudi(self.root)

        # Corrupt .replacecommit fails loudly too.
        (hoodie / "20260101000260.rollback").unlink()
        (hoodie / "20260101000200.replacecommit").write_bytes(b"\xff\xfe\xfdcorrupt-replace")
        with self.assertRaisesRegex(ValueError, "cannot decode Hudi replacecommit"):
            tables.from_hudi(self.root)

    def test_cli_fit_hudi(self):
        destination = Path(self.directory.name) / "hudi-plan.json"
        output = io.StringIO()
        with redirect_stdout(output):
            main(["fit", str(self.root), str(destination), "--compression", "zstd",
                  "--compression-level", "1"])
        text = output.getvalue()
        self.assertIn("table: Apache Hudi events_hudi", text)
        self.assertIn("2 live files", text)
        self.assertIn("CALL run_clustering(", text)

        with self.assertRaises(SystemExit) as raised, patch("sys.stderr", new_callable=io.StringIO) as err:
            main(["rewrite-table", str(self.root), "--plan", str(destination)])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("Apache Hudi", err.getvalue())


@unittest.skipUnless(HAS_DELTA and HAS_ICEBERG, "deltalake, pyiceberg and sqlalchemy are needed")
class ExampleTests(unittest.TestCase):
    def test_table_maintenance_example_runs(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "table_maintenance.py"
        spec = importlib.util.spec_from_file_location("table_maintenance", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(output):
            module.main(Path(directory), rows=8000)
        text = output.getvalue()
        self.assertIn("sorted rewrite:", text)
        self.assertIn("PyIceberg sorted replace:", text)
        self.assertIn("CALL spark_catalog.system.rewrite_data_files(", text)


if __name__ == "__main__":
    unittest.main()
