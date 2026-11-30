"""Iceberg REST catalog, S3-emulated, and opt-in live S3/GCS cloud table integration tests."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pyarrow as pa

import oparq
from oparq import storage, tables

HAS_DELTA = importlib.util.find_spec("deltalake") is not None
HAS_ICEBERG = (importlib.util.find_spec("pyiceberg") is not None
               and importlib.util.find_spec("sqlalchemy") is not None)
HAS_MOTO = (importlib.util.find_spec("moto") is not None
            and importlib.util.find_spec("boto3") is not None)


def _sample_rows(seed: int, rows: int = 1200) -> pa.Table:
    rng = random.Random(seed)
    return pa.table({
        "region": [rng.choice(["us", "eu"]) for _ in range(rows)],
        "user_id": pa.array([rng.randrange(100) for _ in range(rows)], pa.int64()),
        "status": [rng.choice(["ok", "ok", "fail", "retry"]) for _ in range(rows)],
        "amount": [rng.random() for _ in range(rows)],
    })


def _sorted_table(table: pa.Table) -> pa.Table:
    return table.sort_by([(name, "ascending") for name in table.column_names])


class _LocalIcebergRestServer:
    """Minimal Iceberg REST Catalog HTTP server backed by PyIceberg's SqlCatalog."""

    def __init__(self, warehouse: Path) -> None:
        from pyiceberg.catalog.sql import SqlCatalog
        from pyiceberg.table.update import TableRequirement, TableUpdate
        from pydantic import TypeAdapter

        self.catalog = SqlCatalog(
            "backend",
            uri=f"sqlite:///{warehouse}/rest-backend.db",
            warehouse=warehouse.as_uri(),
        )
        self.lock = threading.Lock()
        req_adapter = TypeAdapter(list[TableRequirement])
        upd_adapter = TypeAdapter(list[TableUpdate])
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return None

            def _send_json(self, status: int, payload: dict) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = urlsplit(self.path).path.rstrip("/")
                if path == "/v1/config":
                    self._send_json(200, {"defaults": {}, "overrides": {}})
                    return
                parts = [unquote(p) for p in path.split("/") if p]
                # /v1/namespaces/{ns}/tables/{tbl}
                if len(parts) == 5 and parts[0] == "v1" and parts[1] == "namespaces" and parts[3] == "tables":
                    ns, tbl = parts[2], parts[4]
                    with server_ref.lock:
                        loaded = server_ref.catalog.load_table((ns, tbl))
                    self._send_json(200, {
                        "metadata-location": loaded.metadata_location,
                        "metadata": loaded.metadata.model_dump(mode="json", by_alias=True),
                        "config": {},
                    })
                    return
                self._send_json(404, {"error": {"message": f"not found: {path}", "type": "NotFound", "code": 404}})

            def do_POST(self) -> None:
                path = urlsplit(self.path).path.rstrip("/")
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                parts = [unquote(p) for p in path.split("/") if p]
                # /v1/namespaces/{ns}/tables/{tbl}
                if len(parts) == 5 and parts[0] == "v1" and parts[1] == "namespaces" and parts[3] == "tables":
                    ns, tbl = parts[2], parts[4]
                    requirements = req_adapter.validate_python(body.get("requirements", []))
                    updates = upd_adapter.validate_python(body.get("updates", []))
                    with server_ref.lock:
                        current = server_ref.catalog.load_table((ns, tbl))
                        response = server_ref.catalog.commit_table(current, requirements, updates)
                    self._send_json(200, {
                        "metadata-location": response.metadata_location,
                        "metadata": response.metadata.model_dump(mode="json", by_alias=True),
                    })
                    return
                self._send_json(404, {"error": {"message": f"not found: {path}", "type": "NotFound", "code": 404}})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def uri(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


@unittest.skipUnless(HAS_ICEBERG, "pyiceberg and sqlalchemy are not installed")
class IcebergRestCatalogIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.warehouse = Path(self.directory.name)
        self.server = _LocalIcebergRestServer(self.warehouse)
        self.server.catalog.create_namespace("analytics")
        table = self.server.catalog.create_table(
            "analytics.events",
            schema=_sample_rows(0).schema,
            properties={"write.parquet.compression-level": "1"},
        )
        with table.update_spec() as update:
            update.add_identity("region")
        for seed in range(2):
            table.append(_sample_rows(seed))
        self.server.start()

    def tearDown(self) -> None:
        self.server.stop()
        self.directory.cleanup()

    def test_rest_catalog_fit_sort_order_and_rewrite_iceberg(self) -> None:
        from pyiceberg.catalog.rest import RestCatalog
        from pyiceberg.table.snapshots import Operation

        rest = RestCatalog("rest_ci", uri=self.server.uri)
        table = rest.load_table("analytics.events")
        before = table.scan().to_arrow()

        plan = oparq.fit_dataset(table, validation_files=0)
        self.assertEqual(plan.table["format"], "iceberg")
        self.assertEqual(plan.table["catalog"], "rest_ci")
        self.assertEqual(plan.table["identifier"], "analytics.events")

        result = tables.rewrite_iceberg(
            table, plan, workers=2, update_sort_order=True,
        )
        self.assertEqual(len(result.partitions), 2)
        self.assertTrue(all(not item.skipped for item in result.partitions))

        reloaded = rest.load_table("analytics.events")
        self.assertEqual(reloaded.current_snapshot().summary.operation, Operation.REPLACE)
        after = reloaded.scan().to_arrow().cast(before.schema)
        self.assertTrue(_sorted_table(before).equals(_sorted_table(after)))

        rerun = tables.rewrite_iceberg(reloaded, plan)
        self.assertTrue(all(item.skipped for item in rerun.partitions))


@unittest.skipUnless(HAS_MOTO, "moto[server] and boto3 are not installed")
class S3EmulatedIntegrationTests(unittest.TestCase):
    """Ephemeral S3-compatible server tests (Moto) running on every PR without live credentials."""

    @classmethod
    def setUpClass(cls) -> None:
        import boto3

        os.environ.setdefault("AWS_EC2_METADATA_DISABLED", "true")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            cls.port = sock.getsockname()[1]
        cls.host = "127.0.0.1"
        cls.endpoint = f"http://{cls.host}:{cls.port}"
        # Run Moto in a subprocess so Rust object_store calls (deltalake) do not
        # contend with Moto's HTTP handler on the Python GIL.
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "moto.server", "-H", cls.host, "-p", str(cls.port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((cls.host, cls.port), timeout=0.2):
                    break
            except OSError:
                if cls.proc.poll() is not None:
                    raise RuntimeError(
                        f"moto.server exited early with code {cls.proc.returncode}"
                    ) from None
                time.sleep(0.05)
        else:
            cls.proc.terminate()
            raise RuntimeError("timed out waiting for moto.server to start")
        cls.bucket = "oparq-ci-bucket"
        cls.s3 = boto3.client(
            "s3",
            endpoint_url=cls.endpoint,
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
            region_name="us-east-1",
        )
        cls.s3.create_bucket(Bucket=cls.bucket)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cls.proc.kill()
            cls.proc.wait(timeout=5)

    def _delta_storage_options(self) -> dict[str, str]:
        return {
            "AWS_ENDPOINT_URL": self.endpoint,
            "AWS_ACCESS_KEY_ID": "testing",
            "AWS_SECRET_ACCESS_KEY": "testing",
            "AWS_REGION": "us-east-1",
            "AWS_ALLOW_HTTP": "true",
            "AWS_S3_ALLOW_UNSAFE_RENAME": "true",
        }

    def _iceberg_s3_properties(self) -> dict[str, str]:
        return {
            "s3.endpoint": self.endpoint,
            "s3.access-key-id": "testing",
            "s3.secret-access-key": "testing",
            "s3.region": "us-east-1",
            "s3.path-style-access": "true",
        }

    def test_s3_plain_parquet_uri_and_storage_options(self) -> None:
        import pyarrow.parquet as pq

        opts = self._delta_storage_options()
        s3_fs = storage.filesystem_from_storage_options(f"s3://{self.bucket}/plain", opts)
        self.assertIsNotNone(s3_fs)
        prefix = f"s3://{self.bucket}/plain-{uuid.uuid4().hex}"
        rng = random.Random(11)
        user_ids = [rng.randrange(40) for _ in range(3000)]
        rows = pa.table({
            "region": [rng.choice(["us", "eu", "ap"]) for _ in range(3000)],
            "user_id": pa.array(user_ids, pa.int64()),
            "payload": [f"https://example.test/tenant/{uid}/item/{rng.randrange(4)}/{uid:04d}" for uid in user_ids],
            "amount": [float(uid * 10 + rng.randrange(5)) for uid in user_ids],
        })
        for idx in range(2):
            loc = storage.resolve_location(f"{prefix}/part-{idx}.parquet", s3_fs)
            pq.write_table(rows, loc.path, filesystem=s3_fs, compression="zstd", compression_level=1)

        plan = oparq.fit_dataset(
            prefix, storage_options=opts,
            compression="zstd", compression_level=1, validation_files=0,
        )
        self.assertTrue(plan.sort_keys)

        dest = f"s3://{self.bucket}/plain-out-{uuid.uuid4().hex}"
        report = oparq.rewrite_dataset(
            prefix, dest, plan=plan,
            source_filesystem=s3_fs, destination_filesystem=s3_fs,
            compression="zstd", compression_level=1,
        )
        self.assertEqual(len(report.files), 2)
        self.assertGreater(sum(item.file_size for item in report.files), 0)

    @unittest.skipUnless(HAS_DELTA, "deltalake is not installed")
    def test_s3_delta_uri_storage_options_fit_and_rewrite(self) -> None:
        from deltalake import DeltaTable, write_deltalake

        opts = self._delta_storage_options()
        uri = f"s3://{self.bucket}/delta-{uuid.uuid4().hex}"
        for seed in range(2):
            write_deltalake(
                uri, _sample_rows(seed, 800), partition_by=["region"],
                mode="append", storage_options=opts,
            )
        before = DeltaTable(uri, storage_options=opts).to_pyarrow_table()

        plan = oparq.fit_dataset(
            uri, storage_options=opts,
            compression="zstd", compression_level=1, validation_files=0,
        )
        self.assertEqual(plan.table["format"], "delta")

        result = tables.rewrite_delta(
            uri, plan, storage_options=opts,
            compression="zstd", compression_level=1, workers=2,
        )
        self.assertEqual(len(result.partitions), 2)
        self.assertTrue(all(not item.skipped for item in result.partitions))

        after = DeltaTable(uri, storage_options=opts).to_pyarrow_table()
        self.assertTrue(_sorted_table(before).equals(_sorted_table(after)))

        rerun = tables.rewrite_delta(uri, plan, storage_options=opts)
        self.assertTrue(all(item.skipped for item in rerun.partitions))

    @unittest.skipUnless(HAS_ICEBERG, "pyiceberg and sqlalchemy are not installed")
    def test_s3_iceberg_fileio_fit_and_rewrite(self) -> None:
        from pyiceberg.catalog.sql import SqlCatalog
        from pyiceberg.table.snapshots import Operation

        s3_props = self._iceberg_s3_properties()
        with tempfile.TemporaryDirectory() as directory:
            catalog = SqlCatalog(
                "s3_ci",
                uri=f"sqlite:///{directory}/catalog.db",
                warehouse=f"s3://{self.bucket}/iceberg-{uuid.uuid4().hex}",
                **s3_props,
            )
            catalog.create_namespace("analytics")
            table = catalog.create_table(
                "analytics.events",
                schema=_sample_rows(0).schema,
                properties={"write.parquet.compression-level": "1"},
            )
            with table.update_spec() as update:
                update.add_identity("region")
            for seed in range(2):
                table.append(_sample_rows(seed, 800))

            before = table.scan().to_arrow()
            plan = oparq.fit_dataset(table, validation_files=0)
            self.assertEqual(plan.table["format"], "iceberg")
            self.assertEqual(plan.table["catalog"], "s3_ci")

            # Also verify opening the S3 Iceberg table directly from its URI with storage_options.
            uri_plan = oparq.fit_dataset(table.location(), storage_options=s3_props, validation_files=0)
            self.assertEqual(uri_plan.table["format"], "iceberg")
            self.assertEqual(uri_plan.table["snapshot"], table.current_snapshot().snapshot_id)

            result = tables.rewrite_iceberg(
                table, plan, workers=2, update_sort_order=True,
            )
            self.assertEqual(len(result.partitions), 2)
            self.assertTrue(all(not item.skipped for item in result.partitions))

            reloaded = catalog.load_table("analytics.events")
            self.assertEqual(reloaded.current_snapshot().summary.operation, Operation.REPLACE)
            after = reloaded.scan().to_arrow().cast(before.schema)
            self.assertTrue(_sorted_table(before).equals(_sorted_table(after)))

            rerun = tables.rewrite_iceberg(reloaded, plan)
            self.assertTrue(all(item.skipped for item in rerun.partitions))


class LiveCloudTableIntegrationTests(unittest.TestCase):
    """Opt-in live S3, GCS, and Iceberg REST catalog integration tests.

    Skipped unless the corresponding environment variable is set.
    """

    def _run_live_delta_roundtrip(self, base_uri: str, storage_options: dict[str, str]) -> None:
        from deltalake import DeltaTable, write_deltalake

        uri = f"{base_uri.rstrip('/')}/oparq-delta-{uuid.uuid4().hex}"
        for seed in range(2):
            write_deltalake(
                uri, _sample_rows(seed, 800), partition_by=["region"],
                mode="append", storage_options=storage_options or None,
            )
        before = DeltaTable(uri, storage_options=storage_options or None).to_pyarrow_table()
        plan = oparq.fit_dataset(uri, storage_options=storage_options or None,
                                 compression="zstd", compression_level=1, validation_files=0)
        result = tables.rewrite_delta(
            uri, plan, storage_options=storage_options or None,
            compression="zstd", compression_level=1, workers=2,
        )
        self.assertEqual(len(result.partitions), 2)
        after = DeltaTable(uri, storage_options=storage_options or None).to_pyarrow_table()
        self.assertTrue(_sorted_table(before).equals(_sorted_table(after)))
        rerun = tables.rewrite_delta(uri, plan, storage_options=storage_options or None)
        self.assertTrue(all(item.skipped for item in rerun.partitions))

    @unittest.skipUnless(HAS_DELTA and os.environ.get("OPARQ_TEST_S3_URI"),
                         "set OPARQ_TEST_S3_URI (and install oparq[delta]) to run live S3 tests")
    def test_live_s3_delta_fit_and_rewrite(self) -> None:
        opts = {}
        if os.environ.get("AWS_REGION"):
            opts["AWS_REGION"] = os.environ["AWS_REGION"]
        self._run_live_delta_roundtrip(os.environ["OPARQ_TEST_S3_URI"], opts)

    @unittest.skipUnless(HAS_DELTA and os.environ.get("OPARQ_TEST_GCS_URI"),
                         "set OPARQ_TEST_GCS_URI (and install oparq[delta]) to run live GCS tests")
    def test_live_gcs_delta_fit_and_rewrite(self) -> None:
        self._run_live_delta_roundtrip(os.environ["OPARQ_TEST_GCS_URI"], {})

    @unittest.skipUnless(
        HAS_ICEBERG and os.environ.get("OPARQ_TEST_ICEBERG_REST_URI")
        and os.environ.get("OPARQ_TEST_ICEBERG_TABLE"),
        "set OPARQ_TEST_ICEBERG_REST_URI and OPARQ_TEST_ICEBERG_TABLE to run live REST catalog tests",
    )
    def test_live_iceberg_rest_catalog(self) -> None:
        from pyiceberg.catalog.rest import RestCatalog

        props = {"uri": os.environ["OPARQ_TEST_ICEBERG_REST_URI"]}
        if os.environ.get("OPARQ_TEST_ICEBERG_WAREHOUSE"):
            props["warehouse"] = os.environ["OPARQ_TEST_ICEBERG_WAREHOUSE"]
        if os.environ.get("OPARQ_TEST_ICEBERG_TOKEN"):
            props["token"] = os.environ["OPARQ_TEST_ICEBERG_TOKEN"]
        catalog = RestCatalog("live_rest", **props)
        table = catalog.load_table(os.environ["OPARQ_TEST_ICEBERG_TABLE"])
        plan = oparq.fit_dataset(table, validation_files=0)
        self.assertEqual(plan.table["format"], "iceberg")
        if os.environ.get("OPARQ_TEST_ICEBERG_ALLOW_WRITE") == "1":
            tables.rewrite_iceberg(table, plan)


if __name__ == "__main__":
    unittest.main()
