"""Iceberg REST catalog and opt-in live S3/GCS cloud table integration tests."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import tempfile
import threading
import unittest
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pyarrow as pa

import oparq
from oparq import tables

HAS_DELTA = importlib.util.find_spec("deltalake") is not None
HAS_ICEBERG = (importlib.util.find_spec("pyiceberg") is not None
               and importlib.util.find_spec("sqlalchemy") is not None)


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
