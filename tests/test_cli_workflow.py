from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from oparq import cli, fit, RewritePlan


class CLIWorkflowTests(unittest.TestCase):
    def test_fit_prefix_then_partition_preserving_rewrite(self):
        table = pa.table({"day": [2, 1, 2, 1], "payload": ["b", "a", "b", "a"]})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input" / "year=2026"
            source.mkdir(parents=True)
            pq.write_table(table, source / "part.parquet", compression="zstd", compression_level=1)
            learned = root / "plan.json"
            output = io.StringIO()
            with redirect_stdout(output):
                cli.main(["fit", str(root / "input"), str(learned), "--prefix", "day",
                          "--algorithms", "weighted,cardinality", "--sample-rows", "4",
                          "--compression-level", "1"])
                cli.main(["rewrite", str(root / "input"), str(root / "output"),
                          "--plan", str(learned), "--compression-level", "1"])
            plan = RewritePlan.load(learned)
            self.assertEqual(plan.prefix_keys, ("day",))
            result = pq.ParquetFile(root / "output" / "year=2026" / "part.parquet").read()
            self.assertEqual(result["day"].to_pylist(), [1, 1, 2, 2])
            self.assertIn("rewritten=1", output.getvalue())

    def test_plan_and_benchmark_compare_orders_when_the_source_level_is_unknown(self):
        import json
        table = pa.table({"group": [index % 3 for index in range(300)],
                          "payload": ["x" * 30 + str(index % 3) for index in range(300)]})
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.parquet"
            # A third-party ZSTD file: the footer names the codec, not the level.
            pq.write_table(table, source, compression="zstd", compression_level=7)
            text, payload = io.StringIO(), io.StringIO()
            with redirect_stdout(text):
                cli.main(["plan", str(source), "--algorithm", "all", "--full"])
                cli.main(["benchmark", str(source), "--algorithms", "none,cardinality"])
            with redirect_stdout(payload):
                cli.main(["plan", str(source), "--json"])
        default = pa.Codec.default_compression_level("zstd")
        self.assertIn(f"trial codec: zstd level {default} (source compression level unknown", text.getvalue())
        self.assertIn(f"codec: zstd level {default} (source compression level unknown", text.getvalue())
        self.assertIn("sample: 300 / 300 rows", text.getvalue())
        trial = json.loads(payload.getvalue())["trial_compression"]
        self.assertEqual((trial["compression"], trial["compression_level"]), ("zstd", None))

    def test_user_errors_exit_with_a_message_instead_of_a_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "missing.parquet")
            stderr = io.StringIO()
            with self.assertRaises(SystemExit) as raised, redirect_stderr(stderr):
                cli.main(["rewrite", missing, str(Path(directory) / "output.parquet")])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("oparq: error: source not found", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_fit_rejects_ignored_algorithm_switch(self):
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.build_parser().parse_args(["fit", "input", "plan.json", "--algorithm", "weighted"])

    def test_rewrite_table_partitions_parser(self):
        self.assertIsNone(cli._partitions([]))
        self.assertEqual(
            cli._partitions(["day=2024-01-01"]),
            [{"day": "2024-01-01"}],
        )
        self.assertEqual(
            cli._partitions(["region=us,day=2024-01-01", "region=eu,day=2024-01-02"]),
            [{"region": "us", "day": "2024-01-01"}, {"region": "eu", "day": "2024-01-02"}],
        )
        self.assertEqual(
            cli._partitions(['{"year": 2026}']),
            [{"year": 2026}],
        )
        self.assertEqual(
            cli._partitions(['[{"year": 2026}, {"year": null}]']),
            [{"year": 2026}, {"year": None}],
        )
        for bad in ("", "no_equals", "=value", "{}", "[]", '{"a": 1', "[123]"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cli._partitions([bad])

    def test_rewrite_table_flag_validation_and_plain_parquet_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plain = root / "plain"
            plain.mkdir()
            table = pa.table({"a": [2, 1], "b": ["x", "y"]})
            pq.write_table(table, plain / "part.parquet", compression="zstd", compression_level=1)
            plan_path = root / "plan.json"
            fit(table, compression="zstd", compression_level=1).save(plan_path)

            # Plain Parquet is refused cleanly.
            stderr = io.StringIO()
            with self.assertRaises(SystemExit) as raised, redirect_stderr(stderr):
                cli.main(["rewrite-table", str(plain), "--plan", str(plan_path)])
            self.assertEqual(raised.exception.code, 1)
            self.assertIn("not a Delta Lake or Iceberg table", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())

            # Missing source exits cleanly.
            stderr = io.StringIO()
            with self.assertRaises(SystemExit) as raised, redirect_stderr(stderr):
                cli.main(["rewrite-table", str(root / "missing"), "--plan", str(plan_path)])
            self.assertEqual(raised.exception.code, 1)
            self.assertIn("source not found", stderr.getvalue())

            # Invalid flag combinations fail via parser.error (exit code 2).
            invalid_cases = [
                ["rewrite-table", str(plain), "--plan", str(plan_path),
                 "--catalog-property", "uri=sqlite:///x.db"],
                ["rewrite-table", "db.events", "--plan", str(plan_path),
                 "--iceberg-catalog", "local", "--storage-option", "AWS_REGION=us-east-1"],
                ["rewrite-table", str(plain), "--plan", str(plan_path),
                 "--update-sort-order"],
                ["rewrite-table", str(plain), "--plan", str(plan_path),
                 "--sort-order-only"],
                ["rewrite-table", "db.events", "--plan", str(plan_path),
                 "--iceberg-catalog", "local", "--sort-order-only", "--partitions", "day=2024-01-01"],
                ["rewrite-table", "db.events", "--plan", str(plan_path),
                 "--iceberg-catalog", "local", "--update-sort-order", "--sort-order-only"],
                ["rewrite-table", str(plain), "--plan", str(plan_path),
                 "--on-delete-files", "apply"],
                ["rewrite-table", "db.events", "--plan", str(plan_path),
                 "--iceberg-catalog", "local", "--sort-order-only", "--dry-run"],
                ["rewrite-table", "db.events", "--plan", str(plan_path),
                 "--iceberg-catalog", "local", "--sort-order-only", "--allow-growth"],
                ["rewrite-table", "db.events", "--plan", str(plan_path),
                 "--iceberg-catalog", "local", "--sort-order-only", "--shard", "0/2"],
                ["rewrite-table", "db.events", "--plan", str(plan_path),
                 "--iceberg-catalog", "local", "--sort-order-only", "--progress"],
                ["rewrite-table", "db.events", "--plan", str(plan_path),
                 "--iceberg-catalog", "local", "--sort-order-only", "--on-delete-files", "skip"],
                ["rewrite-table", "db.events", "--plan", str(plan_path),
                 "--iceberg-catalog", "local", "--sort-order-only", "--max-file-size", "64MiB"],
                ["rewrite-table", "db.events", "--plan", str(plan_path),
                 "--iceberg-catalog", "local", "--sort-order-only", "--memory-budget", "1GiB"],
            ]
            for argv in invalid_cases:
                with self.subTest(argv=argv), self.assertRaises(SystemExit) as raised, redirect_stderr(io.StringIO()):
                    cli.main(argv)
                self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
