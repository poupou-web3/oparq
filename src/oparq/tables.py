"""Delta Lake, Apache Iceberg and Apache Hudi tables: learn on live files, apply with the table.

A table lists its current data files in its own metadata, so its directory
can also hold files the table has already removed (until ``VACUUM``,
orphan-file cleanup or Hudi's cleaner). ``fit_dataset`` therefore resolves a
table through its metadata or library (``deltalake``, ``pyiceberg``, or
Hudi's ``.hoodie`` timeline) and samples only live files:

    plan = oparq.fit_dataset("s3://bucket/events")            # Delta, Iceberg or Hudi root
    plan = oparq.fit_dataset(DeltaTable("s3://bucket/events"))
    plan = oparq.fit_dataset(load_catalog("prod").load_table("db.events"))

A plan is applied through the table's own transactions, which commit the
swap of files atomically: Iceberg's ``rewrite_data_files`` procedure (Spark
SQL) or ``rewrite_iceberg`` (native ``replace`` snapshots via PyIceberg),
Delta's ``OPTIMIZE ... ZORDER BY`` or ``rewrite_delta`` (committed through
delta-rs), and Hudi's ``run_clustering`` procedure. oparq never edits a
table's metadata itself.
"""

from __future__ import annotations

import io
import json
import math
import os
import posixpath
import re
import struct
import tempfile
import threading
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import pyarrow as pa
import pyarrow.fs as fs

from .compaction import TARGET_TOLERANCE, _RollingWriter
from .execution import (
    TASK_OVERHEAD_BYTES, Task, in_shard, parse_shard, parse_size,
    resolve_budget, resolve_workers, run_tasks,
)
from .models import RewritePlan, SortPlan
from .sorting import ChunkedTableGather, take_table, unreorderable_columns, use_chunked_gather
from .storage import (
    ParquetInventory, TableFormatError, filesystem_from_storage_options,
    find_table, read_footers, resolve_location, source_index_options,
)


_FIELD_ID = b"PARQUET:field_id"
_ICEBERG_VERSION = re.compile(r"^v?(\d+)[.-]")
_HUDI_INSTANT = re.compile(r"^(\d+)(?:_(\d+))?\.(commit|deltacommit|replacecommit|clean|rollback)$")


@dataclass(frozen=True)
class TableSource:
    """The live Parquet files of one Delta Lake or Iceberg table snapshot.

    ``files`` are paths in ``filesystem``; ``snapshot`` is the Delta version
    or Iceberg snapshot id they were read from. Column names in data files
    can differ from the table's (Iceberg field ids after a rename, Delta
    column mapping); ``logical`` renames sampled rows to the table's names.
    """

    format: str
    location: str
    filesystem: fs.FileSystem
    root: str
    files: tuple[str, ...]
    sizes: Mapping[str, int]
    snapshot: int | None
    columns: tuple[str, ...]
    partition_columns: tuple[str, ...] = ()
    identifier: str | None = None
    catalog: str | None = None
    properties: Mapping[str, str] = field(default_factory=dict, repr=False)
    field_names: Mapping[int, str] = field(default_factory=dict, repr=False)
    physical_names: Mapping[str, str] = field(default_factory=dict, repr=False)

    def relative_path(self, path: str) -> str:
        return posixpath.relpath(path, self.root or ".")

    def inventory(self, prefix: str | None = None) -> ParquetInventory:
        """Live files (optionally below ``prefix``, relative to the table root)."""

        files = self.files
        if prefix:
            prefix = prefix.strip("/")
            files = tuple(
                path for path in files
                if self.relative_path(path) == prefix
                or self.relative_path(path).startswith(prefix + "/")
            )
        if not files:
            where = f" below {prefix}" if prefix else ""
            raise FileNotFoundError(f"{self.location} has no live Parquet files{where}")
        outside = any(self.relative_path(path).startswith("../") for path in files)
        root = posixpath.commonpath(files) if outside and self.root else self.root
        infos = {path: fs.FileInfo(path, fs.FileType.File, size=self.sizes.get(path))
                 for path in files}
        return ParquetInventory(self.filesystem, root, tuple(sorted(files)), True, infos, self)

    def logical(self, table: pa.Table) -> pa.Table:
        """Rename file columns to the table's current names; drop removed ones."""

        fields, arrays = [], []
        for index, column in enumerate(table.schema):
            name: str | None = column.name
            if self.field_names:
                raw = (column.metadata or {}).get(_FIELD_ID)
                if raw is not None:
                    name = self.field_names.get(int(raw))
            elif self.physical_names:
                name = self.physical_names.get(column.name)
            if name is None:
                continue
            if self.format == "hudi" and name.startswith("_hoodie_"):
                continue
            fields.append(pa.field(name, column.type, column.nullable))
            arrays.append(table.column(index))
        return pa.Table.from_arrays(arrays, schema=pa.schema(fields))

    def compression_manifest(self) -> dict[str, Any] | None:
        """Codec and level the table declares for its writers, if it declares a level."""

        level = self.properties.get("write.parquet.compression-level")
        if self.format != "iceberg" or level is None:
            return None
        codec = self.properties.get("write.parquet.compression-codec", "zstd")
        return {"compression": codec, "compression_level": int(level)}

    def describe(self, files: Sequence[str] | None = None) -> dict[str, Any]:
        """Provenance for a plan; ``files`` is the subset fitted on, if any."""

        used = self.files if files is None else tuple(files)
        info = {
            "format": self.format, "location": self.location,
            "identifier": self.identifier, "catalog": self.catalog,
            "snapshot": self.snapshot, "partition_columns": list(self.partition_columns),
            "files": len(used), "bytes": sum(self.sizes.get(path, 0) for path in used),
        }
        if len(used) != len(self.files):
            info["table_files"] = len(self.files)
        return info


def _require(module: str, extra: str) -> Any:
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(
            f"reading this table needs {module.split('.')[0]}: pip install 'oparq[{extra}]'"
        ) from error


def _is_local(uri: str) -> bool:
    scheme = urlsplit(uri).scheme
    return not scheme or scheme == "file" or len(scheme) == 1  # Windows drive letters


def _local_path(uri: str, decode: bool = True) -> str:
    if not uri.startswith("file:"):
        return str(Path(uri).absolute())
    path = urlsplit(uri).path
    return unquote(path) if decode else path


def _data_location(
    uri: str, filesystem: fs.FileSystem | None, *, decode: bool = True,
) -> tuple[fs.FileSystem, str]:
    """Filesystem and path of a URI.

    Delta Lake log paths are URI-encoded (``decode``); Iceberg locations are
    literal strings, so a ``%`` in them is part of the object name.
    """

    if _is_local(uri):
        local = filesystem if filesystem is not None else fs.LocalFileSystem()
        return local, _local_path(uri, decode)
    if decode or "%" not in uri:
        if filesystem is not None:
            location = resolve_location(uri, filesystem)
            return location.filesystem, location.path
        return fs.FileSystem.from_uri(uri)
    parts = urlsplit(uri)
    path = parts.path if parts.scheme in ("hdfs", "viewfs") else parts.netloc + parts.path
    if filesystem is None:
        filesystem = fs.FileSystem.from_uri(uri)[0]
    return filesystem, filesystem.normalize_path(path)


def from_delta(table: Any, *, filesystem: fs.FileSystem | None = None) -> TableSource:
    """Live files of a ``deltalake.DeltaTable`` at its loaded version.

    Without ``filesystem``, remote files are read through delta-rs's own
    storage (the same credentials and ``storage_options`` as the table),
    unless the table needs reader features its Arrow bridge lacks (deletion
    vectors, column mapping): then Arrow's filesystem for the URI is used.
    Rows hidden by deletion vectors are still sampled; fitting tolerates that.
    """

    location = table.table_uri.rstrip("/")
    actions = pa.table(table.get_add_actions(flatten=True))
    # Log paths are URI-encoded: relative to the root, or absolute (shallow clones).
    raw = actions.column("path").to_pylist()
    relative = [None if "://" in path else unquote(path) for path in raw]
    sizes = actions.column("size_bytes").to_pylist()
    metadata = table.metadata()
    schema = table.schema()
    physical = {}
    for column in schema.fields:
        name = (column.metadata or {}).get("delta.columnMapping.physicalName")
        if name:
            physical[str(name).strip('"')] = column.name
    resolved: fs.FileSystem | None = None
    paths: list[str] = []
    if filesystem is None and not _is_local(location) and None not in relative:
        try:
            dataset = table.to_pyarrow_dataset()
        except Exception:  # deletion vectors or column mapping: use Arrow's filesystem
            dataset = None
        if dataset is not None and len(dataset.files) == len(relative):
            # delta-rs storage rooted at the table: paths are relative to it.
            resolved, root = dataset.filesystem, ""
            paths = [posixpath.normpath(path) for path in relative if path is not None]
    if resolved is None:
        resolved, root = _data_location(location, filesystem)
        paths = [posixpath.join(root, path) if path is not None
                 else _data_location(uri, filesystem)[1]
                 for path, uri in zip(relative, raw)]
    return TableSource(
        format="delta", location=location, filesystem=resolved, root=root,
        files=tuple(paths), sizes=dict(zip(paths, sizes)), snapshot=table.version(),
        columns=tuple(column.name for column in schema.fields),
        partition_columns=tuple(metadata.partition_columns),
        identifier=metadata.name or None, properties=dict(metadata.configuration or {}),
        physical_names=physical,
    )


def from_iceberg(
    table: Any, *, filesystem: fs.FileSystem | None = None,
    catalog: str | None = None, snapshot_id: int | None = None,
) -> TableSource:
    """Live Parquet data files of a PyIceberg table's current (or given) snapshot.

    Without ``filesystem``, files are read through the table's PyArrow FileIO,
    so catalog-vended credentials and FileIO properties apply.
    """

    snapshot = (table.snapshot_by_id(snapshot_id) if snapshot_id is not None
                else table.current_snapshot())
    if snapshot is None:
        raise FileNotFoundError(f"Iceberg table {table.location()} has no snapshot yet")
    pyiceberg_manifest = _require("pyiceberg.manifest", "iceberg")
    tasks = table.scan(snapshot_id=snapshot.snapshot_id).plan_files()
    data = [task.file for task in tasks]
    parquet = [item for item in data if item.file_format == pyiceberg_manifest.FileFormat.PARQUET]
    if not parquet:
        formats = sorted({str(item.file_format) for item in data})
        raise FileNotFoundError(f"Iceberg table {table.location()} has no Parquet data files"
                                + (f" (formats: {', '.join(formats)})" if formats else ""))
    location = table.location().rstrip("/")
    io = getattr(table, "io", None)
    use_io = filesystem is None and hasattr(io, "fs_by_scheme") and hasattr(io, "parse_location")

    def place(uri: str) -> tuple[fs.FileSystem, str]:
        if not use_io or io is None:
            return _data_location(uri, filesystem, decode=False)
        try:
            scheme, netloc, path = io.parse_location(uri, io.properties)
        except TypeError:  # PyIceberg before 0.10 takes only the location
            scheme, netloc, path = io.parse_location(uri)
        return io.fs_by_scheme(scheme, netloc), path

    placed = [place(item.file_path) for item in parquet]
    kinds = {type(item[0]).__name__ for item in placed}
    if len(kinds) > 1:
        raise ValueError(f"Iceberg table {location} spans several filesystems: {sorted(kinds)}")
    resolved = placed[0][0]
    paths = [path for _, path in placed]
    root = place(location)[1]
    schema = table.schema()
    partition_columns = []
    for spec_field in table.spec().fields:
        if type(spec_field.transform).__name__ == "IdentityTransform":
            partition_columns.append(schema.find_column_name(spec_field.source_id))
    # A table opened from its metadata file has no catalog identifier.
    owner = getattr(table, "catalog", None)
    static = type(owner).__name__ == "NoopCatalog"
    name = table.name() if callable(getattr(table, "name", None)) and not static else ()
    identifier = ".".join(name) if name else None
    if catalog is None and not static:
        catalog = getattr(owner, "name", None)
    return TableSource(
        format="iceberg", location=location, filesystem=resolved, root=root,
        files=tuple(paths),
        sizes={path: item.file_size_in_bytes for path, item in zip(paths, parquet)},
        snapshot=snapshot.snapshot_id,
        columns=tuple(column.name for column in schema.fields),
        partition_columns=tuple(partition_columns), identifier=identifier, catalog=catalog,
        properties=dict(table.properties or {}),
        field_names={column.field_id: column.name for column in schema.fields},
    )


def _iceberg_metadata_file(filesystem: fs.FileSystem, root: str) -> str:
    directory = posixpath.join(root, "metadata")
    hint = posixpath.join(directory, "version-hint.text")
    if filesystem.get_file_info(hint).type == fs.FileType.File:
        with filesystem.open_input_stream(hint) as stream:
            version = stream.read().decode().strip()
        for name in (f"v{version}.metadata.json", f"v{version}.gz.metadata.json"):
            if filesystem.get_file_info(posixpath.join(directory, name)).type == fs.FileType.File:
                return name
    candidates = []
    for item in filesystem.get_file_info(fs.FileSelector(directory)):
        name = posixpath.basename(item.path)
        match = _ICEBERG_VERSION.match(name)
        if name.endswith(".metadata.json") and match:
            candidates.append((int(match.group(1)), name))
    if not candidates:
        raise FileNotFoundError(f"no Iceberg metadata file under {directory}")
    return max(candidates)[1]


def _hudi_properties(filesystem: fs.FileSystem, hoodie_dir: str) -> dict[str, str]:
    path = posixpath.join(hoodie_dir, "hoodie.properties")
    if filesystem.get_file_info(path).type != fs.FileType.File:
        return {}
    properties: dict[str, str] = {}
    with filesystem.open_input_stream(path) as stream:
        for raw_line in stream.read().decode("utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith(("#", "!")):
                continue
            for separator in ("=", ":"):
                if separator in line:
                    key, value = line.split(separator, 1)
                    properties[key.strip()] = value.strip()
                    break
    return properties


def _hudi_timeline_files(filesystem: fs.FileSystem, hoodie_dir: str) -> list[tuple[str, str, str, str]]:
    """Completed timeline instants as (order_key, requested_ts, action, path)."""

    directories = [hoodie_dir]
    v1_timeline = posixpath.join(hoodie_dir, "timeline")
    if filesystem.get_file_info(v1_timeline).type == fs.FileType.Directory:
        directories.append(v1_timeline)
    instants: list[tuple[str, str, str, str]] = []
    for directory in directories:
        for item in filesystem.get_file_info(fs.FileSelector(directory)):
            if item.type != fs.FileType.File:
                continue
            name = posixpath.basename(item.path)
            match = _HUDI_INSTANT.match(name)
            if not match:
                continue
            requested, completed, action = match.group(1), match.group(2), match.group(3)
            instants.append((completed or requested, requested, action, item.path))
    instants.sort(key=lambda item: (item[0], item[1]))
    return instants



_AVRO_MAGIC = b"Obj\x01"


class _AvroReader:
    """Minimal spec-compliant Apache Avro binary decoder (for Hudi timeline metadata)."""

    def __init__(self, data: bytes) -> None:
        self._buf = data
        self._pos = 0

    def remaining(self) -> int:
        return len(self._buf) - self._pos

    def read_bytes_raw(self, n: int) -> bytes:
        if n < 0 or self._pos + n > len(self._buf):
            raise ValueError("unexpected end of Avro stream")
        chunk = self._buf[self._pos : self._pos + n]
        self._pos += n
        return chunk

    def read_long(self) -> int:
        shift = 0
        raw = 0
        while True:
            if self._pos >= len(self._buf):
                raise ValueError("truncated Avro varint")
            byte = self._buf[self._pos]
            self._pos += 1
            raw |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                break
            shift += 7
            if shift > 63:
                raise ValueError("Avro varint overflow")
        return (raw >> 1) ^ -(raw & 1)

    def read_bytes(self) -> bytes:
        length = self.read_long()
        return self.read_bytes_raw(length)

    def read_string(self) -> str:
        return self.read_bytes().decode("utf-8")

    def read_map(self, value_reader: Callable[[], Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        while True:
            count = self.read_long()
            if count == 0:
                break
            if count < 0:
                count = -count
                _block_size = self.read_long()
            for _ in range(count):
                key = self.read_string()
                result[key] = value_reader()
        return result

    def read_array(self, item_reader: Callable[[], Any]) -> list[Any]:
        items: list[Any] = []
        while True:
            count = self.read_long()
            if count == 0:
                break
            if count < 0:
                count = -count
                _block_size = self.read_long()
            for _ in range(count):
                items.append(item_reader())
        return items

    def read_datum(self, schema: Any, named: dict[str, Any], namespace: str | None = None) -> Any:
        if isinstance(schema, str):
            if schema == "null":
                return None
            if schema == "boolean":
                return bool(self.read_bytes_raw(1)[0])
            if schema in ("int", "long"):
                return self.read_long()
            if schema == "float":
                return struct.unpack("<f", self.read_bytes_raw(4))[0]
            if schema == "double":
                return struct.unpack("<d", self.read_bytes_raw(8))[0]
            if schema == "bytes":
                return self.read_bytes()
            if schema == "string":
                return self.read_string()
            resolved = schema if "." in schema or not namespace else f"{namespace}.{schema}"
            target = named.get(resolved) or named.get(schema)
            if target is None:
                raise ValueError(f"unknown Avro type reference: {schema!r}")
            return self.read_datum(target, named, namespace)
        if isinstance(schema, list):
            branch_idx = self.read_long()
            if branch_idx < 0 or branch_idx >= len(schema):
                raise ValueError(f"invalid Avro union branch index: {branch_idx}")
            return self.read_datum(schema[branch_idx], named, namespace)
        if isinstance(schema, dict):
            kind = schema.get("type")
            if kind in ("null", "boolean", "int", "long", "float", "double", "bytes", "string"):
                return self.read_datum(kind, named, namespace)
            ns = schema.get("namespace", namespace)
            if kind == "record":
                name = schema.get("name")
                if name:
                    full = name if "." in name or not ns else f"{ns}.{name}"
                    named[full] = schema
                    named.setdefault(name, schema)
                record: dict[str, Any] = {}
                for field_def in schema.get("fields") or ():
                    record[field_def["name"]] = self.read_datum(field_def["type"], named, ns)
                return record
            if kind == "enum":
                name = schema.get("name")
                if name:
                    full = name if "." in name or not ns else f"{ns}.{name}"
                    named[full] = schema
                    named.setdefault(name, schema)
                symbols = schema["symbols"]
                idx = self.read_long()
                if idx < 0 or idx >= len(symbols):
                    raise ValueError(f"invalid Avro enum index: {idx}")
                return symbols[idx]
            if kind == "fixed":
                name = schema.get("name")
                if name:
                    full = name if "." in name or not ns else f"{ns}.{name}"
                    named[full] = schema
                    named.setdefault(name, schema)
                return self.read_bytes_raw(int(schema["size"]))
            if kind == "array":
                item_schema = schema["items"]
                return self.read_array(lambda: self.read_datum(item_schema, named, ns))
            if kind == "map":
                val_schema = schema["values"]
                return self.read_map(lambda: self.read_datum(val_schema, named, ns))
            return self.read_datum(kind, named, ns)
        raise ValueError(f"unsupported Avro schema node: {schema!r}")


def _read_avro_ocf(raw: bytes, path: str) -> list[Any]:
    """Read an Avro Object Container File (null or deflate codec, or via fastavro)."""

    try:
        import fastavro
    except ImportError:
        fastavro = None
    if fastavro is not None:
        return list(fastavro.reader(io.BytesIO(raw)))

    reader = _AvroReader(raw)
    if reader.read_bytes_raw(4) != _AVRO_MAGIC:
        raise ValueError("missing Avro OCF magic header")
    meta = reader.read_map(reader.read_bytes)
    sync_marker = reader.read_bytes_raw(16)
    schema_bytes = meta.get("avro.schema")
    if not schema_bytes:
        raise ValueError("Avro header missing avro.schema")
    schema = json.loads(schema_bytes.decode("utf-8"))
    codec = (meta.get("avro.codec") or b"null").decode("utf-8")
    if codec not in ("null", "deflate"):
        raise ValueError(
            f"Avro codec {codec!r} in {path!r} is not supported without fastavro "
            "(pip install fastavro)"
        )
    named: dict[str, Any] = {}
    records: list[Any] = []
    while reader.remaining() > 0:
        count = reader.read_long()
        block_size = reader.read_long()
        if count < 0 or block_size < 0:
            raise ValueError("negative Avro block count or size")
        block = reader.read_bytes_raw(block_size)
        marker = reader.read_bytes_raw(16)
        if marker != sync_marker:
            raise ValueError("Avro block sync marker mismatch")
        if codec == "deflate":
            block = zlib.decompress(block, -zlib.MAX_WBITS)
        block_reader = _AvroReader(block)
        for _ in range(count):
            records.append(block_reader.read_datum(schema, named))
    return records


def _decode_hudi_instant(raw: bytes, path: str, action: str) -> dict[str, Any] | None:
    """Decode a Hudi timeline instant (JSON or Avro OCF).

    Rollback and replacecommit instants alter which files are live, so failing
    to decode them raises ``ValueError`` rather than silently sampling rolled-back
    or replaced files.
    """

    must_decode = action in ("rollback", "replacecommit")
    if raw.startswith(_AVRO_MAGIC):
        try:
            records = _read_avro_ocf(raw, path)
        except Exception as error:
            if must_decode:
                raise ValueError(
                    f"cannot decode Avro Hudi {action} instant {path!r}: {error}"
                ) from error
            return None
        if not records:
            return None
        if len(records) == 1 and isinstance(records[0], Mapping):
            return dict(records[0])
        if action == "rollback":
            commits: list[str] = []
            instants_rb: list[Any] = []
            for rec in records:
                if isinstance(rec, Mapping):
                    commits.extend(str(c) for c in (rec.get("commitsRollback") or ()))
                    instants_rb.extend(rec.get("instantsRollback") or ())
            return {"commitsRollback": commits, "instantsRollback": instants_rb}
        for rec in records:
            if isinstance(rec, Mapping):
                return dict(rec)
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        if must_decode:
            raise ValueError(
                f"cannot decode Hudi {action} instant {path!r}: {error}"
            ) from error
        return None
    if not isinstance(payload, dict):
        if must_decode:
            raise ValueError(
                f"unexpected Hudi {action} instant payload in {path!r}: expected object"
            )
        return None
    return payload


def from_hudi(source: str | Path, *, filesystem: fs.FileSystem | None = None) -> TableSource:
    """Live base Parquet files of an Apache Hudi table from its ``.hoodie`` timeline.

    Supports Copy-on-Write tables and base Parquet files of Merge-on-Read
    tables (uncompacted ``.log.*`` delta files are noted in ``properties``).
    """

    import pyarrow.parquet as pq

    location = resolve_location(source, filesystem)
    root = location.path.rstrip("/")
    hoodie_dir = posixpath.join(root, ".hoodie")
    if location.filesystem.get_file_info(hoodie_dir).type != fs.FileType.Directory:
        raise FileNotFoundError(f"no .hoodie metadata directory under {source}")
    properties = _hudi_properties(location.filesystem, hoodie_dir)
    instants = _hudi_timeline_files(location.filesystem, hoodie_dir)
    if not instants:
        raise FileNotFoundError(f"Hudi table {source} has no completed timeline instants")

    rolled_back: set[str] = set()
    parsed: list[tuple[str, str, str, dict[str, Any]]] = []
    for order_key, requested, action, path in instants:
        with location.filesystem.open_input_stream(path) as stream:
            raw = stream.read()
        if not raw.strip():
            continue
        payload = _decode_hudi_instant(raw, path, action)
        if payload is None:
            continue
        if action == "rollback":
            for commit in payload.get("commitsRollback") or ():
                rolled_back.add(str(commit))
            for entry in payload.get("instantsRollback") or ():
                if isinstance(entry, Mapping) and entry.get("commitTime"):
                    rolled_back.add(str(entry["commitTime"]))
        parsed.append((order_key, requested, action, payload))

    active: dict[tuple[str, str], tuple[str, int]] = {}
    latest_snapshot: int | None = None
    for _, requested, action, payload in parsed:
        if requested in rolled_back or action not in ("commit", "deltacommit", "replacecommit"):
            continue
        latest_snapshot = int(requested)
        replaced = payload.get("partitionToReplaceFileIds") or {}
        if isinstance(replaced, Mapping):
            for partition_path, file_ids in replaced.items():
                for file_id in file_ids or ():
                    active.pop((str(partition_path), str(file_id)), None)
        write_stats = payload.get("partitionToWriteStats") or {}
        if isinstance(write_stats, Mapping):
            for partition_path, entries in write_stats.items():
                for entry in entries or ():
                    if not isinstance(entry, Mapping):
                        continue
                    rel_path = entry.get("path")
                    if not rel_path or not str(rel_path).lower().endswith(".parquet"):
                        continue
                    file_id = str(entry.get("fileId") or posixpath.basename(str(rel_path)))
                    size = int(entry.get("fileSizeInBytes") or entry.get("totalWriteBytes") or 0)
                    active[(str(partition_path), file_id)] = (str(rel_path).lstrip("/"), size)

    if not active:
        raise FileNotFoundError(f"Hudi table {source} has no live Parquet base files")

    paths: list[str] = []
    sizes: dict[str, int] = {}
    for rel_path, recorded_size in active.values():
        full_path = posixpath.join(root, rel_path) if root else rel_path
        info = location.filesystem.get_file_info(full_path)
        if info.type != fs.FileType.File:
            continue
        paths.append(full_path)
        sizes[full_path] = info.size if info.size is not None else recorded_size
    if not paths:
        raise FileNotFoundError(f"Hudi table {source} has no reachable live Parquet base files")

    paths.sort()
    schema = pq.read_schema(paths[0], filesystem=location.filesystem)
    columns = tuple(field.name for field in schema if not field.name.startswith("_hoodie_"))
    raw_parts = (properties.get("hoodie.table.partition.fields")
                 or properties.get("hoodie.datasource.write.partitionpath.field") or "")
    partition_columns = tuple(
        item.split(":", 1)[0].strip() for item in raw_parts.split(",") if item.strip()
    )
    uri = _local_path(str(source)) if _is_local(str(source)) else str(source).rstrip("/")
    return TableSource(
        format="hudi", location=uri, filesystem=location.filesystem, root=root,
        files=tuple(paths), sizes=sizes, snapshot=latest_snapshot,
        columns=columns, partition_columns=partition_columns,
        identifier=properties.get("hoodie.table.name") or None,
        properties=properties,
    )


def _uri_for(source: str, path: str, root: str, filesystem_given: bool) -> str:
    """The table root as a URI the table library can open."""

    value = str(source)
    if _is_local(value):
        value = _local_path(value)
    elif filesystem_given and not urlsplit(value).scheme:
        raise ValueError("with a custom filesystem, pass the table as a URI (s3://...) "
                         "or as a DeltaTable / PyIceberg table object")
    relative = posixpath.relpath(path.rstrip("/"), root.rstrip("/") or ".")
    value = value.rstrip("/")
    if relative != ".":
        if not value.endswith("/" + relative):
            raise ValueError(f"cannot locate the table root of {source}")
        value = value[: -len(relative) - 1]
    return value


def open_table(
    source: Any, *, filesystem: fs.FileSystem | None = None,
    storage_options: Mapping[str, str] | None = None,
) -> tuple[TableSource, str | None] | None:
    """Resolve a table from an object, a ``TableSource``, or a path at/inside its root.

    Returns the table and the requested sub-path relative to its root (a
    partition directory, for example), or ``None`` for plain Parquet.
    ``storage_options`` go to delta-rs, or to PyIceberg's FileIO when an
    Iceberg table is opened from its directory (its newest metadata file is
    used; a catalog remains authoritative, so prefer ``catalog.load_table``).
    """

    if isinstance(source, TableSource):
        return source, None
    module = type(source).__module__
    if module.startswith("deltalake"):
        return from_delta(source, filesystem=filesystem), None
    if module.startswith("pyiceberg"):
        return from_iceberg(source, filesystem=filesystem), None
    if not isinstance(source, (str, Path)):
        raise TypeError(f"unsupported source: {type(source).__name__}")
    inferred_fs = (
        filesystem_from_storage_options(str(source), storage_options)
        if filesystem is None else None
    )
    location = resolve_location(source, filesystem or inferred_fs)
    info = location.filesystem.get_file_info(location.path)
    if info.type == fs.FileType.NotFound:
        raise FileNotFoundError(f"source not found: {source}")
    directory = location.path if info.type == fs.FileType.Directory else posixpath.dirname(location.path)
    found = find_table(location.filesystem, directory)
    if found is None:
        return None
    table_format, root = found
    if table_format not in ("delta", "iceberg", "hudi"):
        raise TableFormatError(table_format, root, source)
    uri = _uri_for(str(source), location.path, root, filesystem is not None)
    relative = posixpath.relpath(location.path.rstrip("/"), root.rstrip("/") or ".")
    prefix = None if relative == "." else relative
    if table_format == "delta":
        deltalake = _require("deltalake", "delta")
        table = deltalake.DeltaTable(uri, storage_options=dict(storage_options or {}) or None)
        return from_delta(table, filesystem=filesystem), prefix
    if table_format == "hudi":
        return from_hudi(uri, filesystem=filesystem or inferred_fs), prefix
    pyiceberg_table = _require("pyiceberg.table", "iceberg")
    metadata = f"{uri}/metadata/{_iceberg_metadata_file(location.filesystem, root)}"
    table = pyiceberg_table.StaticTable.from_metadata(metadata, properties=dict(storage_options or {}))
    return from_iceberg(table, filesystem=filesystem), prefix


def table_inventory(
    source: Any, *, filesystem: fs.FileSystem | None = None,
    storage_options: Mapping[str, str] | None = None,
) -> ParquetInventory | None:
    """Live-file inventory of a table source, or ``None`` for plain Parquet."""

    resolved = open_table(source, filesystem=filesystem, storage_options=storage_options)
    if resolved is None:
        return None
    table, prefix = resolved
    return table.inventory(prefix)


# --- Applying a plan with the table's own tools --------------------------------

def _keys(plan: RewritePlan) -> tuple[str, ...]:
    if plan.value_order != "natural":
        raise ValueError("this plan ranks values by frequency, which table engines cannot "
                         "express; fit it with natural-order algorithms (the default)")
    if not plan.sort_keys:
        raise ValueError("the plan keeps input order: there is nothing to apply")
    return plan.sort_keys


def sort_rows(rows: pa.Table, plan: RewritePlan) -> pa.Table:
    """Rows in the plan's order, e.g. rows read through a table's own library.

    Unlike ``plan.for_table``, this does not require the training schema:
    table libraries may return wider or differently encoded types than the
    files a plan was fitted on. Only the sort keys must be present.
    """

    from .core import apply_plan

    return apply_plan(rows, _bind(plan, rows))


def _bind(plan: RewritePlan, rows: pa.Table) -> Any:
    from .models import SortPlan

    keys = _keys(plan)
    missing = sorted(set(keys) - set(rows.column_names))
    if missing:
        raise ValueError(f"plan keys are missing from the rows: {missing}")
    return SortPlan(requested_algorithm=plan.algorithm, algorithm=plan.algorithm,
                    sort_keys=keys, prefix_keys=plan.prefix_keys, profiles=(),
                    total_rows=rows.num_rows, sampled_rows=plan.sampled_rows,
                    null_placement=plan.null_placement,
                    note="learned plan applied by oparq.tables")


def _quote(name: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        return name
    return "`" + name.replace("`", "``") + "`"


def _literal(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _table_info(plan: RewritePlan, expected: str) -> dict[str, Any]:
    info = plan.table or {}
    if info and info.get("format") != expected:
        raise ValueError(f"this plan was fitted on a {info.get('format')} table, not {expected}")
    return info


def iceberg_sort_order(plan: RewritePlan) -> str:
    """The plan as an Iceberg sort order string, e.g. ``"a ASC NULLS LAST, b ASC NULLS LAST"``."""

    nulls = "NULLS LAST" if plan.null_placement == "at_end" else "NULLS FIRST"
    return ", ".join(f"{_quote(name)} ASC {nulls}" for name in _keys(plan))


def _iceberg_name(plan: RewritePlan, table: str | None) -> str:
    info = _table_info(plan, "iceberg")
    if table:
        return table
    if info.get("identifier") and info.get("catalog"):
        return f"{info['catalog']}.{info['identifier']}"
    raise ValueError("pass table='<spark catalog>.<namespace>.<table>': the plan does not "
                     "record the Spark catalog name")


def iceberg_rewrite_sql(
    plan: RewritePlan, table: str | None = None, *,
    target_file_size: int | str | None = None, where: str | None = None,
    rewrite_all: bool = True, partial_progress: bool = True,
) -> str:
    """Spark SQL that sorts an Iceberg table's files by the plan.

    ``table`` is ``catalog.namespace.table`` as Spark knows it. ``rewrite-all``
    is needed to re-sort files that already have a good size: by default the
    procedure only selects small or large files. ``partial-progress`` commits
    groups as they finish, so a long rewrite keeps its progress on failure.
    """

    name = _iceberg_name(plan, table)
    catalog, _, identifier = name.partition(".")
    if not identifier:
        raise ValueError("table must include its Spark catalog: catalog.namespace.table")
    options = {}
    if rewrite_all:
        options["rewrite-all"] = "true"
    if partial_progress:
        options["partial-progress.enabled"] = "true"
    if target_file_size is not None:
        options["target-file-size-bytes"] = str(parse_size(target_file_size))
    arguments = [f"table => {_literal(identifier)}", "strategy => 'sort'",
                 f"sort_order => {_literal(iceberg_sort_order(plan))}"]
    if options:
        pairs = ", ".join(f"{_literal(key)}, {_literal(value)}" for key, value in options.items())
        arguments.append(f"options => map({pairs})")
    if where:
        arguments.append(f"where => {_literal(where)}")
    body = ",\n  ".join(arguments)
    return f"CALL {catalog}.system.rewrite_data_files(\n  {body}\n)"


def iceberg_write_order_sql(plan: RewritePlan, table: str | None = None) -> str:
    """Spark SQL (Iceberg SQL extensions) that makes future writes use the plan's order."""

    return f"ALTER TABLE {_iceberg_name(plan, table)} WRITE ORDERED BY {iceberg_sort_order(plan)}"


def apply_iceberg_sort_order(table: Any, plan: RewritePlan) -> None:
    """Set a PyIceberg table's default sort order to the plan (a metadata commit).

    Engines that honour the table's sort order (Spark, Flink, and the
    ``rewrite_data_files`` sort strategy without an explicit order) then use it.
    PyIceberg itself does not sort rows when it writes.
    """

    sorting = _require("pyiceberg.table.sorting", "iceberg")
    transforms = _require("pyiceberg.transforms", "iceberg")
    nulls = (sorting.NullOrder.NULLS_LAST if plan.null_placement == "at_end"
             else sorting.NullOrder.NULLS_FIRST)
    with table.update_sort_order() as update:
        for name in _keys(plan):
            update.asc(name, transforms.IdentityTransform(), nulls)


def zorder_columns(plan: RewritePlan, limit: int | None = 1) -> list[str]:
    """Leading plan keys for a Z-order, which interleaves rather than sorts.

    Z-order gives each column an equal share of the curve, so trailing keys
    break up the long runs that the leading keys create: on the benchmark
    data, every key added after the first made files larger. A sorted
    rewrite (``rewrite_delta``) applies the whole plan.
    """

    keys = list(_keys(plan))
    return keys if limit is None else keys[:limit]


def delta_optimize_sql(
    plan: RewritePlan, table: str | None = None, *,
    where: str | None = None, limit: int | None = 1,
) -> str:
    """Spark SQL ``OPTIMIZE ... ZORDER BY`` for a Delta table.

    ``table`` defaults to ``delta.`<location>``` from the fitted plan. ``where``
    may filter on partition columns only.
    """

    info = _table_info(plan, "delta")
    if table is None:
        location = info.get("location")
        if not location:
            raise ValueError("pass table=: the plan does not record a Delta table location")
        table = "delta.`" + location.replace("`", "``") + "`"
    columns = ", ".join(_quote(name) for name in zorder_columns(plan, limit))
    condition = f" WHERE {where}" if where else ""
    return f"OPTIMIZE {table}{condition} ZORDER BY ({columns})"


def hudi_clustering_options(plan: RewritePlan) -> dict[str, str]:
    """Hudi writer/clustering options that sort files by the plan."""

    _table_info(plan, "hudi")
    return {
        "hoodie.clustering.inline": "true",
        "hoodie.clustering.plan.strategy.sort.columns": ",".join(_keys(plan)),
    }


def hudi_clustering_sql(
    plan: RewritePlan, table: str | None = None, *, predicate: str | None = None,
) -> str:
    """Spark SQL ``CALL run_clustering(...)`` for an Apache Hudi table."""

    info = _table_info(plan, "hudi")
    target = table or info.get("identifier")
    arguments: list[str] = []
    if target:
        arguments.append(f"table => {_literal(target)}")
    elif info.get("location"):
        arguments.append(f"path => {_literal(info['location'])}")
    else:
        raise ValueError("pass table=: the plan does not record a Hudi table name or location")
    if predicate:
        arguments.append(f"predicate => {_literal(predicate)}")
    arguments.append(f"order => {_literal(','.join(_keys(plan)))}")
    return f"CALL run_clustering({', '.join(arguments)})"


def table_commands(
    plan: RewritePlan, *, table: str | None = None,
    target_file_size: int | str | None = None,
) -> dict[str, str]:
    """Ready-to-run maintenance for the table the plan was fitted on, by tool."""

    info = plan.table or {}
    if info.get("format") == "iceberg":
        name = table
        if name is None:
            catalog = info.get("catalog") or "<catalog>"
            name = f"{catalog}.{info.get('identifier') or '<namespace>.<table>'}"
        size_argument = (f", target_file_size={parse_size(target_file_size)}"
                         if target_file_size is not None else "")
        return {
            "oparq + PyIceberg: sort by the whole plan (atomic replace snapshot)":
                f"oparq.tables.rewrite_iceberg(table, plan{size_argument})",
            "Spark SQL: set the table's write order": iceberg_write_order_sql(plan, name),
            "Spark SQL: sort existing files": iceberg_rewrite_sql(
                plan, name, target_file_size=target_file_size),
            "PyIceberg: set the table's sort order":
                "oparq.tables.apply_iceberg_sort_order(table, plan)",
        }
    if info.get("format") == "delta":
        columns = zorder_columns(plan)
        size = (f", target_size={parse_size(target_file_size)}"
                if target_file_size is not None else "")
        location = info.get("location")
        size_argument = (f", target_file_size={parse_size(target_file_size)}"
                         if target_file_size is not None else "")
        return {
            "oparq + delta-rs: sort by the whole plan (commits like OPTIMIZE)":
                f"oparq.tables.rewrite_delta({location!r}, plan{size_argument})",
            "Spark SQL: Z-order on the leading key": delta_optimize_sql(plan, table),
            "delta-rs: Z-order on the leading key":
                f"DeltaTable({location!r}).optimize.z_order({columns!r}{size})",
        }
    if info.get("format") == "hudi":
        options = hudi_clustering_options(plan)
        props = "\n".join(f"{key}={value}" for key, value in options.items())
        return {
            "Spark SQL: cluster existing files": hudi_clustering_sql(plan, table),
            "Hudi write config: cluster on write": props,
        }
    raise ValueError("this plan was not fitted on a Delta Lake, Iceberg or Hudi table")


# --- Sorted rewrite of a Delta table, committed like OPTIMIZE --------------------

# Reader features whose files oparq can read and rewrite unchanged.
_DELTA_READER_FEATURES = {"timestampNtz", "v2Checkpoint", "vacuumProtocolCheck",
                          "typeWidening", "typeWidening-preview", "columnMapping"}
# Writer features that a plain file rewrite would violate.
# - deletionVectors: deltalake 1.6 omits DV descriptors from get_add_actions and
#   cannot apply DVs on read or pass them on RemoveAction.
# - rowTracking: deltalake AddAction does not expose baseRowId / defaultRowCommitVersion.
# - icebergCompat*: committing through create_write_transaction does not update
#   the companion UniForm Iceberg metadata.
_DELTA_BLOCKED_FEATURES = {"deletionVectors", "rowTracking",
                           "icebergCompatV1", "icebergCompatV2", "icebergWriterCompatV1"}
_STATS_STRING_LIMIT = 32
_PLAN_METADATA = b"oparq.sort_plan"


@dataclass(frozen=True)
class DeltaPartitionRewrite:
    """One partition of ``rewrite_delta``: its files before and after."""

    partition: dict[str, str | None]
    files_removed: int
    files_added: int
    bytes_before: int
    bytes_after: int
    rows: int
    version: int | None
    skipped: bool = False
    skip_reason: str | None = None


@dataclass(frozen=True)
class DeltaRewriteResult:
    location: str
    partitions: tuple[DeltaPartitionRewrite, ...]
    shard: tuple[int, int] | None = None
    dry_run: bool = False

    @property
    def bytes_before(self) -> int:
        return sum(item.bytes_before for item in self.partitions if not item.skipped)

    @property
    def bytes_after(self) -> int:
        return sum(item.bytes_after for item in self.partitions if not item.skipped)

    @property
    def version(self) -> int | None:
        versions = [item.version for item in self.partitions if item.version is not None]
        return max(versions) if versions else None


@dataclass(frozen=True)
class IcebergPartitionRewrite:
    """One partition of ``rewrite_iceberg``: its files before and after."""

    partition: dict[str, Any]
    files_removed: int
    files_added: int
    bytes_before: int
    bytes_after: int
    rows: int
    snapshot_id: int | None
    skipped: bool = False
    skip_reason: str | None = None


@dataclass(frozen=True)
class IcebergRewriteResult:
    location: str
    partitions: tuple[IcebergPartitionRewrite, ...]
    shard: tuple[int, int] | None = None
    dry_run: bool = False

    @property
    def bytes_before(self) -> int:
        return sum(item.bytes_before for item in self.partitions if not item.skipped)

    @property
    def bytes_after(self) -> int:
        return sum(item.bytes_after for item in self.partitions if not item.skipped)

    @property
    def snapshot_id(self) -> int | None:
        snapshots = [item.snapshot_id for item in self.partitions if item.snapshot_id is not None]
        return snapshots[-1] if snapshots else None


def _check_delta_protocol(table: Any) -> None:
    protocol = table.protocol()
    reader = set(protocol.reader_features or ())
    writer = set(protocol.writer_features or ())
    mapping = (table.metadata().configuration or {}).get("delta.columnMapping.mode", "none")
    blocked = sorted((reader - _DELTA_READER_FEATURES) | (writer & _DELTA_BLOCKED_FEATURES))
    bad_mapping = mapping not in (None, "none", "name", "id")
    if protocol.min_reader_version > 3 or blocked or bad_mapping:
        detail = ", ".join(blocked) or f"column mapping mode {mapping}"
        raise ValueError(
            f"rewrite_delta does not rewrite tables with {detail}: their files carry "
            "information a plain rewrite would lose. Use OPTIMIZE ... ZORDER BY instead "
            "(delta_optimize_sql, or DeltaTable.optimize.z_order with zorder_columns).")


def _delta_physical_schema(
    delta_schema: Any, arrow_schema: pa.Schema, mapping: str | None,
) -> tuple[pa.Schema, dict[str, str]]:
    """Map logical Delta schema to physical Parquet schema (preserving field IDs)."""

    if mapping not in ("name", "id"):
        return arrow_schema, {field.name: field.name for field in arrow_schema}

    def map_field(delta_field: Any, arrow_field: pa.Field) -> pa.Field:
        meta_src = delta_field.metadata or {}
        phys_raw = meta_src.get("delta.columnMapping.physicalName")
        phys_name = str(phys_raw).strip('"') if phys_raw else arrow_field.name
        field_id = meta_src.get("delta.columnMapping.id")
        meta = dict(arrow_field.metadata or {})
        if field_id is not None:
            meta[_FIELD_ID] = str(field_id).encode("utf-8")
        arrow_type = arrow_field.type
        delta_type = getattr(delta_field, "type", None)
        if pa.types.is_struct(arrow_type) and delta_type is not None and hasattr(delta_type, "fields"):
            children = [
                map_field(d_child, a_child)
                for d_child, a_child in zip(delta_type.fields, arrow_type)
            ]
            arrow_type = pa.struct(children)
        return pa.field(phys_name, arrow_type, nullable=arrow_field.nullable, metadata=meta or None)

    fields = []
    logical_to_physical: dict[str, str] = {}
    for delta_field, arrow_field in zip(delta_schema.fields, arrow_schema):
        mapped = map_field(delta_field, arrow_field)
        fields.append(mapped)
        logical_to_physical[arrow_field.name] = mapped.name
    return pa.schema(fields, metadata=arrow_schema.metadata), logical_to_physical


def _delta_partition_string(value: Any) -> str | None:
    """A typed partition value in the Delta log's string form."""

    import datetime
    from decimal import Decimal

    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, datetime.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(datetime.UTC).replace(tzinfo=None)
        text = value.strftime("%Y-%m-%d %H:%M:%S")
        return text + (f".{value.microsecond:06d}" if value.microsecond else "")
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, (int, str, Decimal)):
        return str(value)
    raise ValueError(f"unsupported Delta partition value type: {type(value).__name__}")


def _milliseconds(scalar: pa.Scalar, *, ceiling: bool) -> str:
    import datetime

    factor = {"s": None, "ms": 1, "us": 1_000, "ns": 1_000_000}[scalar.type.unit]
    value = scalar.value
    if factor is None:
        millis = value * 1000
    else:
        millis = -((-value) // factor) if ceiling else value // factor
    moment = datetime.datetime(1970, 1, 1) + datetime.timedelta(milliseconds=millis)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


class _DeltaStatsAccumulator:
    """Streaming exact per-file Delta statistics accumulator."""

    def __init__(self, schema: pa.Schema) -> None:
        self.schema = schema
        self.num_rows = 0
        self.nulls: dict[str, int] = {}
        self.minimum: dict[str, Any] = {}
        self.maximum: dict[str, Any] = {}
        self._omitted: set[str] = set()
        for col_field in schema:
            if not pa.types.is_nested(col_field.type):
                self.nulls[col_field.name] = 0

    def update(self, batch: pa.RecordBatch | pa.Table) -> None:
        import pyarrow.compute as pc

        self.num_rows += batch.num_rows
        for name, column in zip(batch.schema.names, batch.columns):
            kind = column.type
            if pa.types.is_nested(kind):
                continue
            self.nulls[name] = self.nulls.get(name, 0) + column.null_count
            if column.null_count == len(column) or name in self._omitted:
                continue
            signed = pa.types.is_integer(kind) and pa.types.is_signed_integer(kind)
            utc = pa.types.is_timestamp(kind) and kind.tz in ("UTC", "+00:00", "Etc/UTC")
            text = pa.types.is_string(kind) or pa.types.is_large_string(kind)
            if not (signed or utc or text or pa.types.is_date32(kind)):
                continue
            bounds = pc.min_max(column)
            low_s, high_s = bounds["min"], bounds["max"]
            if utc:
                low = _milliseconds(low_s, ceiling=False)
                high = _milliseconds(high_s, ceiling=True)
            else:
                low, high = low_s.as_py(), high_s.as_py()
                if text and max(len(low), len(high)) > _STATS_STRING_LIMIT:
                    self._omitted.add(name)
                    self.minimum.pop(name, None)
                    self.maximum.pop(name, None)
                    continue
                if pa.types.is_date32(kind):
                    low, high = low.isoformat(), high.isoformat()
            if name not in self.minimum or low < self.minimum[name]:
                self.minimum[name] = low
            if name not in self.maximum or high > self.maximum[name]:
                self.maximum[name] = high

    def to_json(self) -> str:
        return json.dumps({"numRecords": self.num_rows, "minValues": self.minimum,
                           "maxValues": self.maximum, "nullCount": self.nulls},
                          separators=(",", ":"))


def _delta_stats(table: pa.Table) -> str:
    """Exact per-file statistics in the Delta log's JSON form.

    Readers skip files with these bounds, so a wrong bound loses rows.
    Bounds are written only for types whose comparison is unambiguous:
    integers, dates, short strings and UTC timestamps (widened to whole
    milliseconds). Floats are omitted (NaN ordering differs between writers).
    """

    accumulator = _DeltaStatsAccumulator(table.schema)
    accumulator.update(table)
    return accumulator.to_json()


def _matches(partition: Mapping[str, Any],
             selections: Sequence[Mapping[str, Any]] | None) -> bool:
    if selections is None:
        return True
    return any(all(partition.get(key) == value for key, value in selection.items())
               for selection in selections)


def _already_sorted(
    source: TableSource, paths: Sequence[str], plan: RewritePlan,
    *, footers: Sequence[Any] | None = None,
) -> bool:
    """Whether every file was written by oparq with this plan's keys."""

    loaded = list(footers) if footers is not None else read_footers(source.filesystem, paths)
    for footer in loaded:
        metadata = footer.metadata or {}
        try:
            recorded = json.loads(metadata[_PLAN_METADATA])
        except (KeyError, ValueError):
            return False
        if (list(recorded.get("sort_keys", ())) != list(plan.sort_keys)
                or recorded.get("null_placement", "at_end") != plan.null_placement):
            return False
    return True


def _table_index_options(
    footers: Sequence[Any],
    output_schema: pa.Schema,
    *,
    output_group_rows: int,
    field_names: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Rebuild source page indexes and bloom filters aligned to ``output_schema``."""

    options = source_index_options(footers, output_group_rows=output_group_rows)
    blooms = options.get("bloom_filter_options")
    if not blooms:
        return options
    rename_map: dict[str, str] = {}
    if field_names:
        for footer in footers:
            footer_schema = footer.schema.to_arrow_schema()
            for field in footer_schema:
                raw_id = (field.metadata or {}).get(_FIELD_ID)
                if raw_id is not None:
                    logical = field_names.get(int(raw_id))
                    if logical:
                        rename_map[field.name] = logical
    output_names = set(output_schema.names)
    aligned: dict[str, dict[str, Any]] = {}
    for col_path, spec in blooms.items():
        head, sep, tail = col_path.partition(".")
        mapped_head = rename_map.get(head, head)
        if mapped_head not in output_names:
            continue
        mapped_path = f"{mapped_head}{sep}{tail}" if sep else mapped_head
        prev = aligned.get(mapped_path)
        if prev is None or spec.get("ndv", 0) > prev.get("ndv", 0):
            aligned[mapped_path] = spec
    if aligned:
        options["bloom_filter_options"] = aligned
    else:
        options.pop("bloom_filter_options", None)
    return options


def _write_sorted_partition(
    paths: Sequence[str],
    *,
    read_filesystem: fs.FileSystem,
    write_filesystem: fs.FileSystem,
    read_schema: pa.Schema,
    sort_keys: Sequence[str],
    recorded_keys: Sequence[str],
    plan: RewritePlan,
    before_bytes: int,
    target_bytes: int,
    max_bytes: int | None = None,
    compression: Any,
    compression_level: Any,
    row_group_size: int | None,
    make_target: Callable[[int], tuple[str, str]],
    sort_backend: str = "arrow",
    memory_limit: str = "6GB",
    temp_directory: str | Path | None = None,
    max_temp_directory_size: str = "18GB",
    duckdb_threads: int = 4,
    compute_delta_stats: bool = False,
    read_batches: Callable[[], Iterator[pa.RecordBatch]] | None = None,
    footers: Sequence[Any] | None = None,
    field_names: Mapping[int, str] | None = None,
    observe: Callable[[pa.Table], None] | None = None,
) -> tuple[list[tuple[str, str, int, str | None]], int]:
    """Read, sort (Arrow or DuckDB spilling), split and stream one partition's files."""

    import contextlib

    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    from .core import plan_permutation
    from .storage import compression_metadata, effective_compression_level

    if sort_backend not in ("arrow", "duckdb"):
        raise ValueError("sort_backend must be 'arrow' or 'duckdb'")

    loaded_footers = (
        list(footers) if footers is not None
        else read_footers(read_filesystem, paths)
    )
    total_rows = sum(footer.num_rows for footer in loaded_footers)
    group_rows = min(row_group_size or 1_048_576, 64 * 1_048_576)
    effective_level = effective_compression_level(compression, compression_level)

    metadata = dict(read_schema.metadata or {})
    metadata[_PLAN_METADATA] = json.dumps({
        "algorithm": plan.algorithm,
        "sort_keys": list(recorded_keys),
        "prefix_keys": list(plan.prefix_keys),
        "null_placement": plan.null_placement,
        "value_order": plan.value_order,
    }, separators=(",", ":")).encode("utf-8")
    metadata[b"oparq.compression"] = compression_metadata(compression, effective_level)
    annotated = read_schema.with_metadata(metadata)

    sorting_columns = (
        pq.SortingColumn.from_ordering(
            annotated,
            [(name, "ascending") for name in sort_keys],
            null_placement=plan.null_placement,
        )
        if sort_keys and hasattr(pq, "SortingColumn") else None
    )
    index_options = _table_index_options(
        loaded_footers, annotated,
        output_group_rows=min(group_rows, max(1, total_rows)),
        field_names=field_names,
    )
    writer_options: dict[str, Any] = {
        "compression": compression,
        "compression_level": effective_level,
        "sorting_columns": sorting_columns,
        **index_options,
    }

    targets: list[tuple[str, str]] = []
    accumulators: dict[int, _DeltaStatsAccumulator] = {}

    def next_target(index: int) -> str:
        raw, target = make_target(index)
        targets.append((raw, target))
        return target

    def record_group(file_index: int, group: pa.Table) -> None:
        acc = accumulators.get(file_index)
        if acc is None:
            acc = _DeltaStatsAccumulator(read_schema)
            accumulators[file_index] = acc
        acc.update(group)

    writer = _RollingWriter(
        write_filesystem,
        "",
        annotated,
        writer_options,
        target_bytes=target_bytes,
        max_bytes=max_bytes,
        total_rows=total_rows,
        group_rows=group_rows,
        prior_bytes_per_row=(before_bytes / total_rows if total_rows else None),
        make_target=next_target,
        on_group=(record_group if compute_delta_stats else None),
    )

    written: list[tuple[str, str, int, str | None]] = []
    is_local = isinstance(write_filesystem, fs.LocalFileSystem)
    try:
        if sort_backend == "duckdb":
            from .engines import duckdb_sorted_batches

            source_batches = (
                read_batches() if read_batches is not None else
                ds.dataset(paths, schema=read_schema, filesystem=read_filesystem,
                           format="parquet").scanner(batch_size=262_144).to_batches()
            )
            with contextlib.ExitStack() as stack:
                if temp_directory is None:
                    spill_dir: str | Path = stack.enter_context(
                        tempfile.TemporaryDirectory(prefix="oparq-table-sort-")
                    )
                else:
                    spill_dir = stack.enter_context(
                        tempfile.TemporaryDirectory(prefix="oparq-part-", dir=str(temp_directory))
                    )
                sorted_iter = stack.enter_context(duckdb_sorted_batches(
                    read_schema, source_batches, sort_keys,
                    temp_directory=spill_dir,
                    memory_limit=memory_limit,
                    max_temp_directory_size=max_temp_directory_size,
                    threads=duckdb_threads,
                    null_placement=plan.null_placement,
                ))
                for batch in sorted_iter:
                    if batch.num_rows == 0:
                        continue
                    writer.write(
                        pa.Table.from_batches([batch], schema=read_schema)
                        .replace_schema_metadata(annotated.metadata)
                    )
        else:
            if read_batches is not None:
                rows = pa.Table.from_batches(list(read_batches()), schema=read_schema)
            else:
                rows = ds.dataset(paths, schema=read_schema, filesystem=read_filesystem,
                                  format="parquet").to_table()
            rows = rows.replace_schema_metadata(annotated.metadata)
            if observe is not None:
                observe(rows)
            if sort_keys and rows.num_rows > 1:
                blocked = unreorderable_columns(rows.schema)
                if blocked:
                    raise ValueError(f"cannot apply the plan: Arrow cannot reorder {blocked}")
            physical_plan = SortPlan(
                requested_algorithm=plan.algorithm, algorithm=plan.algorithm,
                sort_keys=tuple(sort_keys), prefix_keys=(), profiles=(),
                total_rows=rows.num_rows, sampled_rows=plan.sampled_rows,
                null_placement=plan.null_placement, note="learned plan applied by oparq.tables",
            )
            permutation = plan_permutation(rows, physical_plan)
            if permutation is None:
                if rows.num_rows > 0:
                    writer.write(rows)
            else:
                chunked = (
                    ChunkedTableGather(rows)
                    if use_chunked_gather(rows, group_rows) else None
                )
                for offset in range(0, rows.num_rows, group_rows):
                    indices = permutation.slice(offset, group_rows)
                    group = (
                        chunked.take(indices) if chunked is not None
                        else take_table(rows, indices)
                    )
                    writer.write(group)
                    del group
        files = writer.finish()
        for file_index, ((temporary, final, _rows), (raw, target)) in enumerate(
            zip(files, targets)
        ):
            if is_local:
                os.replace(temporary, final)
            else:
                write_filesystem.move(temporary, final)
            size = write_filesystem.get_file_info(final).size
            stats = (
                (accumulators.get(file_index) or _DeltaStatsAccumulator(read_schema)).to_json()
                if compute_delta_stats else None
            )
            written.append((raw, target, size, stats))
        return written, writer.written_rows
    except BaseException:
        writer.abort()
        for _, target, _, _ in written:
            try:
                write_filesystem.delete_file(target)
            except OSError:
                pass
        raise


def _delta_shard_key(values: frozenset[tuple[str, str | None]]) -> str:
    return json.dumps(sorted((k, v) for k, v in values), separators=(",", ":"))


def _iceberg_shard_key(group_key: tuple[int, tuple[tuple[str, Any], ...]]) -> str:
    spec_id, part_items = group_key
    normalized = [[k, None if v is None else str(v)] for k, v in part_items]
    return json.dumps([spec_id, normalized], separators=(",", ":"))


def _run_partitions(
    keys: Sequence[Any],
    process: Callable[[Any, Callable[[pa.Table], None] | None], Any],
    *,
    workers: int,
    budget: int | None,
    progress: Callable[[Any, int, int], None] | None,
    task_info: Callable[[Any], tuple[str, int, int, Any, int | None]],
) -> list[Any]:
    total = len(keys)
    if total == 0:
        return []
    if workers == 1 or total == 1:
        results: list[Any] = []
        for index, key in enumerate(keys, start=1):
            item = process(key, None)
            results.append(item)
            if progress is not None:
                progress(item, index, total)
        return results
    def _make_part_runner(k: Any) -> Callable[[Callable[[pa.Table], None]], Any]:
        return lambda observe: process(k, observe)
    tasks: list[Task] = []
    for index, key in enumerate(keys):
        kind, rows, size, schema_key, fixed_estimate = task_info(key)
        tasks.append(Task(
            index=index,
            kind=kind,
            rows=rows,
            size=size,
            schema_key=schema_key,
            run=_make_part_runner(key),
            fixed_estimate=fixed_estimate,
        ))
    completed = 0

    def on_done(_task: Task, item: Any) -> None:
        nonlocal completed
        completed += 1
        if progress is not None:
            progress(item, completed, total)

    assert budget is not None
    by_index = run_tasks(tasks, workers=workers, budget=budget, on_done=on_done)
    return [by_index[index] for index in range(total)]


def rewrite_delta(
    table: Any, plan: RewritePlan, *,
    partitions: Sequence[Mapping[str, str | None]] | None = None,
    target_file_size: int | str = "512MiB",
    max_file_size: int | str | None = None,
    compression: Any = None, compression_level: Any = None,
    row_group_size: int | None = None,
    storage_options: Mapping[str, str] | None = None,
    filesystem: fs.FileSystem | None = None,
    sort_backend: str = "arrow",
    memory_limit: str = "6GB",
    temp_directory: str | Path | None = None,
    max_temp_directory_size: str = "18GB",
    duckdb_threads: int = 4,
    workers: int = 1,
    memory_budget: int | str | None = None,
    max_attempts: int = 5,
    force: bool = False,
    allow_growth: bool = False,
    dry_run: bool = False,
    progress: Callable[[DeltaPartitionRewrite, int, int], None] | None = None,
    shard: str | tuple[int, int] | None = None,
) -> DeltaRewriteResult:
    """Sort a Delta table's files by ``plan``, committed like ``OPTIMIZE``.

    For each partition, the live files are read, sorted by the plan (in memory
    with Arrow, or spilling to disk with ``sort_backend="duckdb"``), written
    beside them as files of about ``target_file_size``, and swapped in by a
    delta-rs transaction that removes exactly the files read and marks the
    change as a rewrite (``dataChange=false``), so streaming readers and change
    data feed ignore it. Each partition is its own commit, so an interrupted
    run keeps the partitions already done; a rerun skips files oparq already
    wrote with these keys (``force`` rewrites them anyway). Set ``workers > 1``
    to sort and write multiple partitions concurrently while serializing log
    commits.

    By default, a rewritten partition is committed only when its candidate
    files are strictly smaller than the files they would replace; otherwise
    the candidate files are removed and the partition is skipped with
    ``skip_reason="no_size_reduction"`` (pass ``allow_growth=True`` to commit
    anyway). ``dry_run=True`` previews affected partitions without writing
    files or committing. ``progress(result, completed, total)`` is called on
    the caller thread as each partition finishes. ``shard="i/N"`` or ``(i, N)``
    processes only partitions whose canonical key hashes to shard ``i`` of
    ``N``, so independent workers or machines never overlap.

    The commit is optimistic: before committing, the table is reloaded and
    every file read must still be live; the commit then fails rather than
    applying on top of a concurrent change, and is retried up to
    ``max_attempts`` times. A concurrent append is kept; a concurrent
    delete, update or compaction of the same files aborts the partition and
    removes the files written for it.

    ``partitions`` selects partitions by their log values, e.g.
    ``[{"day": "2024-01-01"}]`` (``None`` for a null value). Codec and level
    default to the plan's. Tables with ``columnMapping`` (``name`` or ``id``
    mode) are supported with physical column names and ``PARQUET:field_id``
    preserved. Tables with deletion vectors, row tracking or Iceberg
    compatibility (UniForm) are refused: use ``OPTIMIZE ... ZORDER BY``
    (``delta_optimize_sql``) for those.
    """

    import time
    import uuid

    deltalake = _require("deltalake", "delta")
    transaction = _require("deltalake.transaction", "delta")
    exceptions = _require("deltalake.exceptions", "delta")
    if not hasattr(transaction, "RemoveAction"):
        raise ImportError("rewrite_delta needs deltalake 1.6.4 or later: "
                          "pip install -U 'oparq[delta]'")
    keys = _keys(plan)
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive")
    workers = resolve_workers(workers)
    if sort_backend not in ("arrow", "duckdb"):
        raise ValueError("sort_backend must be 'arrow' or 'duckdb'")
    parsed_shard = parse_shard(shard)
    target_bytes = parse_size(target_file_size)
    max_bytes = (
        parse_size(max_file_size) if max_file_size is not None
        else int(TARGET_TOLERANCE * target_bytes)
    )
    if max_bytes < target_bytes:
        raise ValueError("max_file_size must not be smaller than target_file_size")
    budget = (
        resolve_budget(memory_budget) if workers > 1
        else (parse_size(memory_budget) if memory_budget is not None else None)
    )
    if not isinstance(table, deltalake.DeltaTable):
        table = deltalake.DeltaTable(str(table), storage_options=dict(storage_options or {}) or None)
    _check_delta_protocol(table)
    source = from_delta(table, filesystem=filesystem)
    partition_columns = list(source.partition_columns)
    mapping_mode = (table.metadata().configuration or {}).get("delta.columnMapping.mode", "none")
    arrow_schema = pa.schema(table.schema().to_arrow())
    physical_schema, logical_to_physical = _delta_physical_schema(
        table.schema(), arrow_schema, mapping_mode,
    )
    physical_partition_names = {logical_to_physical[name] for name in partition_columns}
    data_schema = pa.schema(
        [field for field in physical_schema if field.name not in physical_partition_names],
        metadata=physical_schema.metadata,
    )
    logical_data_names = [field.name for field in arrow_schema if field.name not in partition_columns]
    missing = sorted(set(keys) - set(logical_data_names))
    if missing:
        raise ValueError(f"plan keys are not data columns of this table: {missing}")
    physical_sort_keys = tuple(logical_to_physical[key] for key in keys)
    actions = pa.table(table.get_add_actions(flatten=True)).to_pylist()
    raw_partitions = {frozenset(item.items()) for item in table.partitions()} if partition_columns else {frozenset()}
    groups: dict[frozenset, list[tuple[str, str, int, int | None]]] = {}
    for action, path in zip(actions, source.files):
        values = frozenset((name, _delta_partition_string(action.get(f"partition.{name}")))
                           for name in partition_columns)
        if values not in raw_partitions:
            raise ValueError(f"cannot reproduce the log's partition values for {action['path']}")
        raw_records = action.get("num_records")
        num_records = int(raw_records) if raw_records is not None else None
        groups.setdefault(values, []).append((action["path"], path, action["size_bytes"], num_records))
    settings = {"compression": plan.compression if compression is None else compression,
                "compression_level": (plan.compression_level if compression_level is None
                                      else compression_level)}
    ordered_keys = [
        values for values in sorted(groups, key=lambda item: sorted((k, v or "") for k, v in item))
        if _matches(dict(values), partitions) and in_shard(_delta_shard_key(values), parsed_shard)
    ]
    commit_lock = threading.Lock()
    committed_any = False

    schema_key = tuple((field.name, str(field.type)) for field in data_schema)
    duckdb_estimate = (
        int(parse_size(memory_limit) * 1.25) + 2 * TASK_OVERHEAD_BYTES
        if sort_backend == "duckdb" else None
    )

    def process_partition(
        values: frozenset,
        observe: Callable[[pa.Table], None] | None = None,
    ) -> DeltaPartitionRewrite:
        nonlocal committed_any
        partition = dict(values)
        files = groups[values]
        paths = [path for _, path, _, _ in files]
        before = sum(size for _, _, size, _ in files)
        part_footers = read_footers(source.filesystem, paths)
        if not force and _already_sorted(source, paths, plan, footers=part_footers):
            return DeltaPartitionRewrite(
                partition, 0, 0, before, before, 0, None,
                skipped=True, skip_reason="already_sorted",
            )
        if dry_run:
            row_count = sum(footer.num_rows for footer in part_footers)
            return DeltaPartitionRewrite(
                partition, len(files), 0, before, before, row_count, None,
                skipped=False, skip_reason=None,
            )
        directory = posixpath.dirname(files[0][0])

        def make_target(_index: int) -> tuple[str, str]:
            name = f"part-{uuid.uuid4().hex}-oparq.parquet"
            raw = f"{directory}/{name}" if directory else name
            target = posixpath.join(source.root, unquote(raw))
            return raw, target

        written, row_count = _write_sorted_partition(
            paths,
            read_filesystem=source.filesystem,
            write_filesystem=source.filesystem,
            read_schema=data_schema,
            sort_keys=physical_sort_keys,
            recorded_keys=keys,
            plan=plan,
            before_bytes=before,
            target_bytes=target_bytes,
            max_bytes=max_bytes,
            compression=settings["compression"],
            compression_level=settings["compression_level"],
            row_group_size=row_group_size,
            make_target=make_target,
            sort_backend=sort_backend,
            memory_limit=memory_limit,
            temp_directory=temp_directory,
            max_temp_directory_size=max_temp_directory_size,
            duckdb_threads=duckdb_threads,
            compute_delta_stats=True,
            footers=part_footers,
            observe=observe,
        )
        after = sum(size for _, _, size, _ in written)
        if not allow_growth and after >= before:
            for _, target, _, _ in written:
                try:
                    source.filesystem.delete_file(target)
                except OSError:
                    pass
            return DeltaPartitionRewrite(
                partition, 0, 0, before, before, row_count, None,
                skipped=True, skip_reason="no_size_reduction",
            )
        committing = False
        try:
            now = int(time.time() * 1000)
            # Column-mapped Delta logs key partitionValues by physical column name.
            partition_values = {logical_to_physical.get(key, key): value
                                for key, value in partition.items()}
            # Actions take decoded paths; delta-rs encodes them in the log.
            commit = [transaction.AddAction(unquote(raw), size, partition_values, now, False,
                                            stats or "{}")
                      for raw, _, size, stats in written]
            commit += [transaction.RemoveAction(unquote(raw), False, now, size, partition_values)
                       for raw, _, size, _ in files]
            removed = {raw for raw, _, _, _ in files}
            properties = deltalake.CommitProperties(
                max_commit_retries=0,
                custom_metadata={"oparq.operation": "sorted rewrite",
                                 "oparq.sort_keys": json.dumps(list(keys))})
            with commit_lock:
                if committed_any:
                    table.update_incremental()
                for attempt in range(max_attempts):
                    if attempt:
                        table.update_incremental()
                    live = set(pa.table(table.get_add_actions(flatten=True)).column("path").to_pylist())
                    if not removed <= live:
                        raise RuntimeError(
                            f"partition {partition or '(table)'} changed while it was rewritten "
                            "(a concurrent delete, update or compaction); nothing was committed")
                    try:
                        committing = True
                        table.create_write_transaction(
                            commit, mode="append", schema=table.schema(),
                            partition_by=partition_columns or None, commit_properties=properties)
                        committing = False
                        break
                    except exceptions.CommitFailedError:
                        # Another commit took this version: nothing of ours landed.
                        committing = False
                        continue
                else:
                    raise RuntimeError(f"could not commit partition {partition or '(table)'} after "
                                       f"{max_attempts} attempts: the table kept changing")
                table.update_incremental()
                committed_any = True
                version = table.version()
        except BaseException:
            # After any other commit error the outcome is unknown, so the files
            # stay: if they were committed the table needs them, and if not,
            # VACUUM removes them as orphans.
            if not committing:
                for _, target, _, _ in written:
                    try:
                        source.filesystem.delete_file(target)
                    except OSError:
                        pass
            raise
        return DeltaPartitionRewrite(
            partition, len(files), len(written), before, after,
            row_count, version)

    def delta_task_info(values: frozenset) -> tuple[str, int, int, Any, int | None]:
        files = groups[values]
        size = sum(item[2] for item in files)
        if dry_run:
            return "copy", 0, size, schema_key, None
        known_rows = [item[3] for item in files]
        if all(r is not None for r in known_rows):
            rows = sum(r for r in known_rows if r is not None)
        else:
            rows = sum(footer.num_rows for footer in read_footers(source.filesystem, [item[1] for item in files]))
        return sort_backend, rows, size, schema_key, duckdb_estimate

    results = _run_partitions(
        ordered_keys, process_partition,
        workers=workers, budget=budget, progress=progress, task_info=delta_task_info,
    )
    return DeltaRewriteResult(source.location, tuple(results), shard=parsed_shard, dry_run=dry_run)


# --- Native sorted rewrite of an Iceberg table (atomic REPLACE snapshot) ---------

def _iceberg_data_file(
    io: Any, table_metadata: Any, file_path: str,
    *, spec_id: int, partition_record: Any,
) -> Any:
    """Build a PyIceberg ``DataFile`` for ``file_path`` under ``spec_id``."""

    import pyarrow.parquet as pq

    pyiceberg_pyarrow = _require("pyiceberg.io.pyarrow", "iceberg")
    pyiceberg_manifest = _require("pyiceberg.manifest", "iceberg")

    input_file = io.new_input(file_path)
    with input_file.open() as input_stream:
        parquet_metadata = pq.read_metadata(input_stream)
    schema = table_metadata.schema()
    check_compat = getattr(pyiceberg_pyarrow, "_check_pyarrow_schema_compatible", None)
    if check_compat is not None:
        check_compat(
            schema, parquet_metadata.schema.to_arrow_schema(),
            format_version=table_metadata.format_version,
        )
    statistics = pyiceberg_pyarrow.data_file_statistics_from_parquet_metadata(
        parquet_metadata=parquet_metadata,
        stats_columns=pyiceberg_pyarrow.compute_statistics_plan(schema, table_metadata.properties),
        parquet_column_mapping=pyiceberg_pyarrow.parquet_path_to_id_mapping(schema),
    )
    data_file = pyiceberg_manifest.DataFile.from_args(
        content=pyiceberg_manifest.DataFileContent.DATA,
        file_path=file_path,
        file_format=pyiceberg_manifest.FileFormat.PARQUET,
        partition=partition_record,
        file_size_in_bytes=len(input_file),
        sort_order_id=None,
        equality_ids=None,
        key_metadata=None,
        **statistics.to_serialized_dict(),
    )
    data_file.spec_id = spec_id
    return data_file


def _coerce_iceberg_partition_value(name: str, value: Any, field_type: Any) -> Any:
    """Coerce a partition filter value (including CLI strings) to Iceberg's internal form."""

    import datetime
    import uuid
    from decimal import Decimal

    if value is None or field_type is None:
        return value

    types_mod = _require("pyiceberg.types", "iceberg")
    literals_mod = _require("pyiceberg.expressions.literals", "iceberg")

    if isinstance(field_type, types_mod.StringType):
        return value
    if isinstance(value, str) and value.strip().lower() == "null":
        return None
    if isinstance(field_type, types_mod.BooleanType):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered == "true":
                return True
            if lowered == "false":
                return False
        raise ValueError(f"invalid boolean value {value!r} for Iceberg partition field {name!r}")
    if isinstance(field_type, (types_mod.IntegerType, types_mod.LongType)):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError as error:
                raise ValueError(
                    f"invalid integer value {value!r} for Iceberg partition field {name!r}"
                ) from error
        raise ValueError(f"invalid integer value {value!r} for Iceberg partition field {name!r}")
    if isinstance(field_type, (types_mod.FloatType, types_mod.DoubleType)):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.strip())
            except ValueError as error:
                raise ValueError(
                    f"invalid float value {value!r} for Iceberg partition field {name!r}"
                ) from error
        raise ValueError(f"invalid float value {value!r} for Iceberg partition field {name!r}")
    if isinstance(field_type, types_mod.DateType):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
            return literals_mod.literal(value).to(field_type).value
        if isinstance(value, str):
            text = value.strip()
            try:
                return literals_mod.literal(text).to(field_type).value
            except ValueError:
                try:
                    return int(text)
                except ValueError as error:
                    raise ValueError(
                        f"invalid date value {value!r} for Iceberg partition field {name!r}"
                    ) from error
        raise ValueError(f"invalid date value {value!r} for Iceberg partition field {name!r}")
    if isinstance(field_type, (types_mod.TimestampType, types_mod.TimestamptzType)):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, datetime.datetime):
            return literals_mod.literal(value).to(field_type).value
        if isinstance(value, str):
            text = value.strip()
            if isinstance(field_type, types_mod.TimestamptzType) and text.endswith(("Z", "z")):
                text = text[:-1] + "+00:00"
            try:
                return literals_mod.literal(text).to(field_type).value
            except ValueError:
                try:
                    return int(text)
                except ValueError as error:
                    raise ValueError(
                        f"invalid timestamp value {value!r} for Iceberg partition field {name!r}"
                    ) from error
        raise ValueError(f"invalid timestamp value {value!r} for Iceberg partition field {name!r}")
    if isinstance(field_type, types_mod.TimeType):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, (datetime.time, str)):
            try:
                return literals_mod.literal(value).to(field_type).value
            except ValueError as error:
                raise ValueError(
                    f"invalid time value {value!r} for Iceberg partition field {name!r}"
                ) from error
        raise ValueError(f"invalid time value {value!r} for Iceberg partition field {name!r}")
    if isinstance(field_type, types_mod.DecimalType):
        from decimal import InvalidOperation

        if isinstance(value, Decimal):
            return value
        if isinstance(value, str) or (isinstance(value, (int, float)) and not isinstance(value, bool)):
            try:
                return Decimal(str(value).strip())
            except InvalidOperation as error:
                raise ValueError(
                    f"invalid decimal value {value!r} for Iceberg partition field {name!r}"
                ) from error
        raise ValueError(f"invalid decimal value {value!r} for Iceberg partition field {name!r}")
    if isinstance(field_type, types_mod.UUIDType):
        if isinstance(value, uuid.UUID):
            return value
        if isinstance(value, bytes):
            return uuid.UUID(bytes=value)
        if isinstance(value, str):
            try:
                return uuid.UUID(value.strip())
            except ValueError as error:
                raise ValueError(
                    f"invalid UUID value {value!r} for Iceberg partition field {name!r}"
                ) from error
        raise ValueError(f"invalid UUID value {value!r} for Iceberg partition field {name!r}")
    return value


def _coerce_iceberg_partitions(
    table: Any,
    selections: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    if selections is None:
        return None
    schemas = [table.schema()]
    if callable(getattr(table, "schemas", None)):
        schemas.extend(table.schemas().values())
    field_types: dict[str, Any] = {}
    for spec in table.specs().values():
        for spec_field in spec.fields:
            if spec_field.name in field_types:
                continue
            source_field = None
            for schema in schemas:
                try:
                    source_field = schema.find_field(spec_field.source_id)
                    break
                except ValueError:
                    continue
            if source_field is not None:
                field_types[spec_field.name] = spec_field.transform.result_type(
                    source_field.field_type
                )
    return [
        {
            key: _coerce_iceberg_partition_value(key, value, field_types.get(key))
            for key, value in selection.items()
        }
        for selection in selections
    ]


def _iceberg_partition_expression(spec: Any, partition_record: Any) -> Any:
    """BooleanExpression over ``spec``'s partition fields matching ``partition_record``."""

    expr_mod = _require("pyiceberg.expressions", "iceberg")
    if not spec.fields:
        return expr_mod.AlwaysTrue()
    terms = []
    for spec_field, value in zip(spec.fields, partition_record):
        if value is None:
            terms.append(expr_mod.IsNull(spec_field.name))
        elif isinstance(value, float) and math.isnan(value):
            terms.append(expr_mod.IsNaN(spec_field.name))
        else:
            terms.append(expr_mod.EqualTo(spec_field.name, value))
    result = terms[0]
    for term in terms[1:]:
        result = expr_mod.And(result, term)
    return result


def _iceberg_manifest_evaluator(
    table_metadata: Any, spec_id: int, partition_record: Any,
) -> Callable[[Any], bool]:
    """Manifest summary evaluator scoped to ``(spec_id, partition_record)``."""

    visitors = _require("pyiceberg.expressions.visitors", "iceberg")
    spec = table_metadata.specs()[spec_id]
    if not spec.fields:
        return lambda _manifest: True
    part_expr = _iceberg_partition_expression(spec, partition_record)
    schemas = [table_metadata.schema()]
    if hasattr(table_metadata, "schemas"):
        schemas.extend(table_metadata.schemas)
    for schema in schemas:
        try:
            return visitors.manifest_evaluator(spec, schema, part_expr, case_sensitive=True)
        except ValueError:
            continue
    return lambda _manifest: True


def _validate_iceberg_partition_live(
    table_metadata: Any,
    io_obj: Any,
    snapshot: Any,
    *,
    spec_id: int,
    partition_record: Any,
    removed_paths: set[str],
    expected_deletes: Mapping[str, frozenset[str]],
    partition_label: str,
) -> None:
    """Verify source files are live and delete files are unchanged for ONE partition only.

    Only manifests matching ``(spec_id, partition_record)`` (and relevant
    delete manifests when present) are opened, avoiding full-table manifest scans.
    """

    pyiceberg_manifest = _require("pyiceberg.manifest", "iceberg")
    pyiceberg_table = _require("pyiceberg.table", "iceberg")

    if snapshot is None:
        raise RuntimeError(
            f"partition {partition_label} changed while it was rewritten "
            "(a concurrent delete, update or compaction); nothing was committed"
        )
    manifests = snapshot.manifests(io_obj)
    eval_manifest = _iceberg_manifest_evaluator(table_metadata, spec_id, partition_record)

    found_entries: dict[str, Any] = {}
    for manifest in manifests:
        if manifest.content != pyiceberg_manifest.ManifestContent.DATA:
            continue
        if manifest.partition_spec_id != spec_id or not eval_manifest(manifest):
            continue
        for entry in manifest.fetch_manifest_entry(io_obj, discard_deleted=True):
            data_file = entry.data_file
            if (
                data_file.content == pyiceberg_manifest.DataFileContent.DATA
                and data_file.file_path in removed_paths
            ):
                found_entries[data_file.file_path] = entry
                if len(found_entries) == len(removed_paths):
                    break
        if len(found_entries) == len(removed_paths):
            break

    if not removed_paths <= set(found_entries):
        raise RuntimeError(
            f"partition {partition_label} changed while it was rewritten "
            "(a concurrent delete, update or compaction); nothing was committed"
        )

    min_data_seq = min((entry.sequence_number or 0) for entry in found_entries.values())
    delete_manifests = [
        manifest for manifest in manifests
        if manifest.content == pyiceberg_manifest.ManifestContent.DELETES
        and (manifest.sequence_number or 0) >= min_data_seq
        and (manifest.partition_spec_id != spec_id or eval_manifest(manifest))
    ]
    if not delete_manifests:
        if any(expected_deletes.get(fp) for fp in removed_paths):
            raise RuntimeError(
                f"partition {partition_label} gained delete files while it was "
                "rewritten; nothing was committed"
            )
        return

    delete_index = pyiceberg_table.DeleteFileIndex()
    eq_deletes: list[tuple[int, str]] = []
    for manifest in delete_manifests:
        for entry in manifest.fetch_manifest_entry(io_obj, discard_deleted=True):
            df = entry.data_file
            if df.content == pyiceberg_manifest.DataFileContent.POSITION_DELETES:
                if df.spec_id == spec_id and df.partition == partition_record:
                    delete_index.add_delete_file(entry, partition_key=df.partition)
            elif df.content == pyiceberg_manifest.DataFileContent.EQUALITY_DELETES:
                if df.spec_id != spec_id or df.partition == partition_record:
                    eq_deletes.append((entry.sequence_number or 0, df.file_path))

    for fp, data_entry in found_entries.items():
        seq = data_entry.sequence_number or 0
        pos_paths = {
            d.file_path for d in delete_index.for_data_file(
                seq, data_entry.data_file, partition_key=data_entry.data_file.partition,
            )
        }
        eq_paths = {path for eq_seq, path in eq_deletes if eq_seq > seq}
        current = frozenset(pos_paths | eq_paths)
        if current != expected_deletes.get(fp, frozenset()):
            raise RuntimeError(
                f"partition {partition_label} gained delete files while it was "
                "rewritten; nothing was committed"
            )


def _iceberg_replace_producer(
    transaction: Any, io_obj: Any, snapshot_properties: dict[str, str],
    *,
    spec_id: int | None = None,
    partition_record: Any = None,
    removed_paths: set[str] | None = None,
    expected_deletes: Mapping[str, frozenset[str]] | None = None,
    partition_label: str = "(table)",
) -> Any:
    """Build a PyIceberg snapshot producer that commits an Operation.REPLACE snapshot."""

    pyiceberg_manifest = _require("pyiceberg.manifest", "iceberg")
    snapshots = _require("pyiceberg.table.snapshots", "iceberg")
    snapshot_mod = _require("pyiceberg.table.update.snapshot", "iceberg")

    overwrite_base: Any = snapshot_mod._OverwriteFiles

    class _ReplaceDataFiles(overwrite_base):
        _added_data_files: list[Any]
        _deleted_data_files: list[Any]
        _operation: Any

        def _build_manifest_evaluator(self, manifest_spec_id: int) -> Callable[[Any], bool]:
            if spec_id is None:
                return super()._build_manifest_evaluator(manifest_spec_id)
            if manifest_spec_id != spec_id:
                return lambda _manifest: False
            return _iceberg_manifest_evaluator(
                self._transaction.table_metadata, spec_id, partition_record,
            )

        def _validate_concurrency(self) -> None:
            # REPLACE only swaps the exact files we read; concurrent appends
            # are safe, and _validate_required_deletes still rejects any
            # concurrent delete/compaction of our source files. We also re-check
            # only this partition's manifests on retry so new delete files abort.
            if expected_deletes and removed_paths and spec_id is not None and self._parent_snapshot_id is not None:
                parent_snapshot = self._transaction.table_metadata.snapshot_by_id(
                    self._parent_snapshot_id,
                )
                _validate_iceberg_partition_live(
                    self._transaction.table_metadata,
                    self._io,
                    parent_snapshot,
                    spec_id=spec_id,
                    partition_record=partition_record,
                    removed_paths=removed_paths,
                    expected_deletes=expected_deletes,
                    partition_label=partition_label,
                )
            return None

        def _manifests(self) -> list[Any]:
            default_spec_id = self._transaction.table_metadata.default_spec_id
            if not self._added_data_files or all(
                df.spec_id == default_spec_id for df in self._added_data_files
            ):
                return super()._manifests()
            # Group added files by their own spec_id so partition-evolved files
            # are written into manifests carrying their PartitionSpec rather
            # than the table's current default spec.
            added_by_spec: dict[int, list[Any]] = {}
            for data_file in self._added_data_files:
                added_by_spec.setdefault(data_file.spec_id, []).append(data_file)
            saved_added = self._added_data_files
            self._added_data_files = []
            try:
                base_manifests = super()._manifests()
            finally:
                self._added_data_files = saved_added
            added_manifests = []
            for added_spec_id, data_files in added_by_spec.items():
                with self.new_manifest_writer(spec=self.spec(added_spec_id)) as writer:
                    for data_file in data_files:
                        writer.add(
                            pyiceberg_manifest.ManifestEntry.from_args(
                                status=pyiceberg_manifest.ManifestEntryStatus.ADDED,
                                snapshot_id=self._snapshot_id,
                                sequence_number=None,
                                file_sequence_number=None,
                                data_file=data_file,
                            )
                        )
                added_manifests.append(writer.to_manifest_file())
            return self._process_manifests(added_manifests + base_manifests)

        def _summary(self, properties: dict[str, str] = snapshot_mod.EMPTY_DICT) -> Any:
            table_metadata = self._transaction.table_metadata
            default_spec_id = table_metadata.default_spec_id
            if all(df.spec_id == default_spec_id for df in self._added_data_files):
                original = self._operation
                self._operation = snapshots.Operation.OVERWRITE
                try:
                    summary = super()._summary(properties)
                finally:
                    self._operation = original
                return snapshots.Summary(
                    operation=snapshots.Operation.REPLACE,
                    **summary.additional_properties,
                )
            from pyiceberg.table import TableProperties

            schema = table_metadata.schema()
            specs = table_metadata.specs()
            limit = int(
                table_metadata.properties.get(
                    TableProperties.WRITE_PARTITION_SUMMARY_LIMIT,
                    TableProperties.WRITE_PARTITION_SUMMARY_LIMIT_DEFAULT,
                )
            )
            ssc = snapshots.SnapshotSummaryCollector(partition_summary_limit=limit)
            for data_file in self._added_data_files:
                ssc.add_file(
                    data_file=data_file,
                    partition_spec=specs[data_file.spec_id],
                    schema=schema,
                )
            for data_file in self._deleted_data_files:
                ssc.remove_file(
                    data_file=data_file,
                    partition_spec=specs[data_file.spec_id],
                    schema=schema,
                )
            previous_snapshot = (
                table_metadata.snapshot_by_id(self._parent_snapshot_id)
                if self._parent_snapshot_id is not None else None
            )
            overwritten = snapshots.update_snapshot_summaries(
                summary=snapshots.Summary(
                    operation=snapshots.Operation.OVERWRITE,
                    **ssc.build(),
                    **properties,
                ),
                previous_summary=(
                    previous_snapshot.summary if previous_snapshot is not None else None
                ),
            )
            return snapshots.Summary(
                operation=snapshots.Operation.REPLACE,
                **overwritten.additional_properties,
            )

    return _ReplaceDataFiles(
        operation=snapshots.Operation.REPLACE,
        transaction=transaction,
        io=io_obj,
        snapshot_properties=snapshot_properties,
    )


def rewrite_iceberg(
    table: Any, plan: RewritePlan, *,
    partitions: Sequence[Mapping[str, Any]] | None = None,
    target_file_size: int | str = "512MiB",
    max_file_size: int | str | None = None,
    compression: Any = None, compression_level: Any = None,
    row_group_size: int | None = None,
    sort_backend: str = "arrow",
    memory_limit: str = "6GB",
    temp_directory: str | Path | None = None,
    max_temp_directory_size: str = "18GB",
    duckdb_threads: int = 4,
    workers: int = 1,
    memory_budget: int | str | None = None,
    max_attempts: int = 5,
    force: bool = False,
    allow_growth: bool = False,
    dry_run: bool = False,
    progress: Callable[[IcebergPartitionRewrite, int, int], None] | None = None,
    shard: str | tuple[int, int] | None = None,
    update_sort_order: bool = False,
    on_delete_files: str = "skip",
) -> IcebergRewriteResult:
    """Sort an Iceberg table's files by ``plan``, committing ``replace`` snapshots.

    For each partition, the live Parquet data files are read (resolving renamed
    columns by ``PARQUET:field_id``), sorted by the plan (in memory with Arrow,
    or spilling to disk with ``sort_backend="duckdb"``), written into the
    table's data location as files of about ``target_file_size`` with Iceberg
    field IDs and column statistics, and swapped in via an atomic Iceberg
    ``replace`` snapshot (which streaming and incremental readers treat as no
    data change). Each partition is its own commit, and a rerun skips
    partitions whose files oparq already wrote with these keys (``force``
    rewrites them anyway). Set ``workers > 1`` to sort and write multiple
    partitions concurrently while serializing catalog commits.

    By default, a rewritten partition is committed only when its candidate
    files are strictly smaller than the files they would replace; otherwise
    the candidate files are removed and the partition is skipped with
    ``skip_reason="no_size_reduction"`` (pass ``allow_growth=True`` to commit
    anyway). ``dry_run=True`` previews affected partitions without writing
    files or committing (and skips ``update_sort_order``).
    ``progress(result, completed, total)`` is called on the caller thread as
    each partition finishes. ``shard="i/N"`` or ``(i, N)`` processes only
    partitions whose canonical key hashes to shard ``i`` of ``N``, so
    independent workers or machines never overlap.

    ``on_delete_files`` controls partitions with active Iceberg delete files:

    - ``"skip"`` (default): skip only partitions with active position or
      equality delete files (``skip_reason="delete_files"``) and rewrite all
      clean partitions.
    - ``"apply"``: rewrite partitions with position delete files through
      PyIceberg's delete-applying scan (bypassing the non-growth guard so
      compacting active deletes always commits; partitions with equality delete
      files are still skipped with ``skip_reason="equality_delete_files"``
      because PyIceberg's Arrow scan does not apply equality deletes).
    - ``"error"``: raise ``ValueError`` if any targeted partition has active
      delete files.

    Pass a catalog-backed PyIceberg ``Table`` (not a read-only ``StaticTable``).
    """

    import uuid

    import pyarrow.parquet as pq

    pyiceberg_manifest = _require("pyiceberg.manifest", "iceberg")
    pyiceberg_pyarrow = _require("pyiceberg.io.pyarrow", "iceberg")
    pyiceberg_exceptions = _require("pyiceberg.exceptions", "iceberg")
    pyiceberg_locations = _require("pyiceberg.table.locations", "iceberg")

    keys = _keys(plan)
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive")
    workers = resolve_workers(workers)
    if sort_backend not in ("arrow", "duckdb"):
        raise ValueError("sort_backend must be 'arrow' or 'duckdb'")
    if on_delete_files not in ("skip", "apply", "error"):
        raise ValueError("on_delete_files must be 'skip', 'apply', or 'error'")
    parsed_shard = parse_shard(shard)
    owner = getattr(table, "catalog", None)
    if type(owner).__name__ == "NoopCatalog" or not hasattr(table, "transaction"):
        raise ValueError("rewrite_iceberg requires a catalog-backed PyIceberg Table "
                         "(load it via catalog.load_table(...), not StaticTable)")

    target_bytes = parse_size(target_file_size)
    max_bytes = (
        parse_size(max_file_size) if max_file_size is not None
        else int(TARGET_TOLERANCE * target_bytes)
    )
    if max_bytes < target_bytes:
        raise ValueError("max_file_size must not be smaller than target_file_size")
    budget = (
        resolve_budget(memory_budget) if workers > 1
        else (parse_size(memory_budget) if memory_budget is not None else None)
    )
    tasks = list(table.scan().plan_files())
    if on_delete_files == "error" and partitions is None and parsed_shard is None and any(task.delete_files for task in tasks):
        raise ValueError(
            "rewrite_iceberg does not rewrite tables with active delete files: "
            "use on_delete_files='skip' or 'apply', or compact deletes with Spark "
            "rewrite_data_files (iceberg_rewrite_sql)."
        )
    non_parquet = [task.file.file_format for task in tasks
                   if task.file.file_format != pyiceberg_manifest.FileFormat.PARQUET]
    if non_parquet:
        raise ValueError(f"rewrite_iceberg supports only Parquet data files (found {non_parquet[0]})")

    source = from_iceberg(table)
    pa_schema = pyiceberg_pyarrow.schema_to_pyarrow(table.schema(), include_field_ids=True)
    missing = sorted(set(keys) - set(pa_schema.names))
    if missing:
        raise ValueError(f"plan keys are not columns of this Iceberg table: {missing}")

    io = table.io
    use_io = hasattr(io, "fs_by_scheme") and hasattr(io, "parse_location")

    def place_uri(uri: str) -> str:
        if not use_io:
            return _data_location(uri, source.filesystem, decode=False)[1]
        try:
            _, _, path = io.parse_location(uri, io.properties)
        except TypeError:
            _, _, path = io.parse_location(uri)
        return path

    specs = table.specs()
    iceberg_schema = table.schema()
    groups: dict[tuple[int, tuple[tuple[str, Any], ...]], list[tuple[Any, str]]] = {}
    group_records: dict[tuple[int, tuple[tuple[str, Any], ...]], Any] = {}
    for task in tasks:
        data_file = task.file
        spec = specs[data_file.spec_id]
        part_items = tuple(
            (spec_field.name, data_file.partition[idx])
            for idx, spec_field in enumerate(spec.fields)
        )
        key = (data_file.spec_id, part_items)
        groups.setdefault(key, []).append((task, place_uri(data_file.file_path)))
        group_records[key] = data_file.partition

    coerced_partitions = _coerce_iceberg_partitions(table, partitions)
    ordered_keys = [
        key for key in sorted(
            groups,
            key=lambda item: (item[0], [(k, "" if v is None else str(v)) for k, v in item[1]]),
        )
        if _matches(dict(key[1]), coerced_partitions) and in_shard(_iceberg_shard_key(key), parsed_shard)
    ]
    if on_delete_files == "error" and any(
        task.delete_files for key in ordered_keys for task, _ in groups[key]
    ):
        raise ValueError(
            "rewrite_iceberg does not rewrite partitions with active delete files: "
            "use on_delete_files='skip' or 'apply', or compact deletes with Spark "
            "rewrite_data_files (iceberg_rewrite_sql)."
        )

    props = dict(table.properties or {})
    default_codec = props.get("write.parquet.compression-codec", plan.compression)
    default_level = (
        int(props["write.parquet.compression-level"])
        if "write.parquet.compression-level" in props else plan.compression_level
    )
    settings = {
        "compression": default_codec if compression is None else compression,
        "compression_level": default_level if compression_level is None else compression_level,
    }
    location_provider = pyiceberg_locations.load_location_provider(
        table_location=table.metadata.location, table_properties=table.metadata.properties,
    )
    partitioning_mod = _require("pyiceberg.partitioning", "iceberg")
    commit_lock = threading.Lock()

    def _align_to_schema(logical: pa.Table) -> pa.Table:
        columns = []
        for arrow_field in pa_schema:
            if arrow_field.name in logical.column_names:
                col = logical.column(arrow_field.name)
                if col.type != arrow_field.type:
                    col = col.cast(arrow_field.type)
            else:
                col = pa.nulls(logical.num_rows, type=arrow_field.type)
            columns.append(col)
        return pa.Table.from_arrays(columns, schema=pa_schema)

    def _read_iceberg_batches(paths: Sequence[str]) -> Iterator[pa.RecordBatch]:
        for path in paths:
            raw_table = pq.read_table(path, filesystem=source.filesystem)
            logical = source.logical(raw_table)
            yield from _align_to_schema(logical).to_batches()

    def _read_iceberg_delete_applied_batches(part_tasks: Sequence[Any]) -> Iterator[pa.RecordBatch]:
        pyiceberg_expressions = _require("pyiceberg.expressions", "iceberg")
        arrow_scan = pyiceberg_pyarrow.ArrowScan(
            table_metadata=table.metadata,
            io=table.io,
            projected_schema=iceberg_schema,
            row_filter=pyiceberg_expressions.AlwaysTrue(),
        )
        for batch in arrow_scan.to_record_batches(part_tasks):
            yield from _align_to_schema(pa.Table.from_batches([batch])).to_batches()

    schema_key = tuple((field.name, str(field.type)) for field in pa_schema)
    duckdb_estimate = (
        int(parse_size(memory_limit) * 1.25) + 2 * TASK_OVERHEAD_BYTES
        if sort_backend == "duckdb" else None
    )

    def process_partition(
        group_key: tuple[int, tuple[tuple[str, Any], ...]],
        observe: Callable[[pa.Table], None] | None = None,
    ) -> IcebergPartitionRewrite:
        spec_id, part_items = group_key
        partition = dict(part_items)
        entries = groups[group_key]
        part_tasks = [item[0] for item in entries]
        old_files = [task.file for task in part_tasks]
        paths = [item[1] for item in entries]
        before = sum(item.file_size_in_bytes for item in old_files)
        part_deletes = [d for task in part_tasks for d in task.delete_files]
        has_deletes = bool(part_deletes)
        if has_deletes:
            if on_delete_files == "skip":
                return IcebergPartitionRewrite(
                    partition, 0, 0, before, before, 0, None,
                    skipped=True, skip_reason="delete_files",
                )
            if any(
                getattr(d, "content", None) != pyiceberg_manifest.DataFileContent.POSITION_DELETES
                for d in part_deletes
            ):
                return IcebergPartitionRewrite(
                    partition, 0, 0, before, before, 0, None,
                    skipped=True, skip_reason="equality_delete_files",
                )
        part_footers = read_footers(source.filesystem, paths)
        if not force and not has_deletes and _already_sorted(source, paths, plan, footers=part_footers):
            return IcebergPartitionRewrite(
                partition, 0, 0, before, before, 0, None,
                skipped=True, skip_reason="already_sorted",
            )
        if dry_run:
            row_count = sum(item.record_count for item in old_files)
            return IcebergPartitionRewrite(
                partition, len(old_files), 0, before, before, row_count, None,
                skipped=False, skip_reason=None,
            )

        spec = specs[spec_id]
        partition_record = group_records[group_key]
        part_key = (
            partitioning_mod.PartitionKey(
                field_values=[
                    partitioning_mod.PartitionFieldValue(spec_field, value)
                    for spec_field, value in zip(spec.fields, partition_record)
                ],
                partition_spec=spec,
                schema=iceberg_schema,
            )
            if spec.fields else None
        )

        def make_target(_index: int) -> tuple[str, str]:
            filename = f"part-{uuid.uuid4().hex}-oparq.parquet"
            uri = location_provider.new_data_location(
                data_file_name=filename, partition_key=part_key,
            )
            return uri, place_uri(uri)

        batch_reader = (
            (lambda: _read_iceberg_delete_applied_batches(part_tasks))
            if has_deletes else (lambda: _read_iceberg_batches(paths))
        )
        written, row_count = _write_sorted_partition(
            paths,
            read_filesystem=source.filesystem,
            write_filesystem=source.filesystem,
            read_schema=pa_schema,
            sort_keys=keys,
            recorded_keys=keys,
            plan=plan,
            before_bytes=before,
            target_bytes=target_bytes,
            max_bytes=max_bytes,
            compression=settings["compression"],
            compression_level=settings["compression_level"],
            row_group_size=row_group_size,
            make_target=make_target,
            sort_backend=sort_backend,
            memory_limit=memory_limit,
            temp_directory=temp_directory,
            max_temp_directory_size=max_temp_directory_size,
            duckdb_threads=duckdb_threads,
            compute_delta_stats=False,
            read_batches=batch_reader,
            footers=part_footers,
            field_names=source.field_names,
            observe=observe,
        )
        if has_deletes and row_count == 0:
            for _, target, _, _ in written:
                try:
                    source.filesystem.delete_file(target)
                except OSError:
                    pass
            written = []
        after = sum(size for _, _, size, _ in written)
        if not allow_growth and not has_deletes and after >= before:
            for _, target, _, _ in written:
                try:
                    source.filesystem.delete_file(target)
                except OSError:
                    pass
            return IcebergPartitionRewrite(
                partition, 0, 0, before, before, row_count, None,
                skipped=True, skip_reason="no_size_reduction",
            )
        committing = False
        try:
            new_data_files = [
                _iceberg_data_file(
                    table.io, table.metadata, uri,
                    spec_id=spec_id, partition_record=partition_record,
                )
                for uri, _, _, _ in written
            ]
            removed_paths = {item.file_path for item in old_files}
            initial_deletes = {
                task.file.file_path: frozenset(d.file_path for d in task.delete_files)
                for task in part_tasks
            }
            snapshot_props = {
                "oparq.operation": "sorted rewrite",
                "oparq.sort_keys": json.dumps(list(keys)),
            }
            partition_label = str(partition or "(table)")
            with commit_lock:
                for _attempt in range(max_attempts):
                    table.refresh()
                    _validate_iceberg_partition_live(
                        table.metadata,
                        table.io,
                        table.current_snapshot(),
                        spec_id=spec_id,
                        partition_record=partition_record,
                        removed_paths=removed_paths,
                        expected_deletes=initial_deletes,
                        partition_label=partition_label,
                    )
                    try:
                        committing = True
                        with table.transaction() as tx:
                            updater = _iceberg_replace_producer(
                                tx, table.io, snapshot_props,
                                spec_id=spec_id,
                                partition_record=partition_record,
                                removed_paths=removed_paths,
                                expected_deletes=initial_deletes,
                                partition_label=partition_label,
                            )
                            for old_file in old_files:
                                updater.delete_data_file(old_file)
                            for new_file in new_data_files:
                                updater.append_data_file(new_file)
                            updater.commit()
                        committing = False
                        break
                    except pyiceberg_exceptions.CommitFailedException:
                        committing = False
                        continue
                else:
                    raise RuntimeError(f"could not commit partition {partition_label} after "
                                       f"{max_attempts} attempts: the table kept changing")
                table.refresh()
                snap = table.current_snapshot()
                snapshot_id = snap.snapshot_id if snap is not None else None
        except BaseException:
            if not committing:
                for _, target, _, _ in written:
                    try:
                        source.filesystem.delete_file(target)
                    except OSError:
                        pass
            raise
        return IcebergPartitionRewrite(
            partition, len(old_files), len(written), before, after,
            row_count, snapshot_id,
        )

    def iceberg_task_info(
        group_key: tuple[int, tuple[tuple[str, Any], ...]],
    ) -> tuple[str, int, int, Any, int | None]:
        entries = groups[group_key]
        old_files = [item[0].file for item in entries]
        size = sum(item.file_size_in_bytes for item in old_files)
        if dry_run:
            return "copy", 0, size, schema_key, None
        rows = sum(item.record_count for item in old_files)
        return sort_backend, rows, size, schema_key, duckdb_estimate

    results = _run_partitions(
        ordered_keys, process_partition,
        workers=workers, budget=budget, progress=progress, task_info=iceberg_task_info,
    )
    if update_sort_order and not dry_run:
        apply_iceberg_sort_order(table, plan)
    return IcebergRewriteResult(source.location, tuple(results), shard=parsed_shard, dry_run=dry_run)


__all__ = [
    "DeltaPartitionRewrite", "DeltaRewriteResult", "IcebergPartitionRewrite",
    "IcebergRewriteResult", "TableFormatError", "TableSource",
    "apply_iceberg_sort_order", "delta_optimize_sql", "from_delta", "from_hudi",
    "from_iceberg", "hudi_clustering_options", "hudi_clustering_sql",
    "iceberg_rewrite_sql", "iceberg_sort_order", "iceberg_write_order_sql",
    "open_table", "rewrite_delta", "rewrite_iceberg", "sort_rows",
    "table_commands", "table_inventory", "zorder_columns",
]
