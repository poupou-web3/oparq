"""Delta Lake and Apache Iceberg tables: learn on live files, apply with the table.

A table lists its current data files in its own metadata, so its directory
can also hold files the table has removed (until ``VACUUM`` or orphan-file
cleanup). ``fit_dataset`` therefore resolves a table through its library,
``deltalake`` (delta-rs) or ``pyiceberg``, and samples only live files:

    plan = oparq.fit_dataset("s3://bucket/events")            # Delta or Iceberg root
    plan = oparq.fit_dataset(DeltaTable("s3://bucket/events"))
    plan = oparq.fit_dataset(load_catalog("prod").load_table("db.events"))

A plan is applied through the table's own transactions, which commit the
swap of files atomically: Iceberg's ``rewrite_data_files`` sort procedure and
write order (Spark SQL built here), PyIceberg's sort order, Delta's
``OPTIMIZE ... ZORDER BY``, and ``rewrite_delta``, which writes sorted files
beside a Delta table's own and commits them through delta-rs. oparq never
edits a table's metadata itself.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import pyarrow as pa
import pyarrow.fs as fs

from .execution import parse_size
from .models import RewritePlan
from .storage import (
    ParquetInventory, TableFormatError, find_table, resolve_location,
)


_FIELD_ID = b"PARQUET:field_id"
_ICEBERG_VERSION = re.compile(r"^v?(\d+)[.-]")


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
    if filesystem is None and not _is_local(location) and None not in relative:
        try:
            dataset = table.to_pyarrow_dataset()
        except Exception:  # deletion vectors or column mapping: use Arrow's filesystem
            dataset = None
        if dataset is not None and len(dataset.files) == len(relative):
            # delta-rs storage rooted at the table: paths are relative to it.
            resolved, root = dataset.filesystem, ""
            paths = [posixpath.normpath(path) for path in relative]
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
        if not use_io:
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
    location = resolve_location(source, filesystem)
    info = location.filesystem.get_file_info(location.path)
    if info.type == fs.FileType.NotFound:
        raise FileNotFoundError(f"source not found: {source}")
    directory = location.path if info.type == fs.FileType.Directory else posixpath.dirname(location.path)
    found = find_table(location.filesystem, directory)
    if found is None:
        return None
    table_format, root = found
    if table_format not in ("delta", "iceberg"):
        raise TableFormatError(table_format, root, source)
    uri = _uri_for(str(source), location.path, root, filesystem is not None)
    relative = posixpath.relpath(location.path.rstrip("/"), root.rstrip("/") or ".")
    prefix = None if relative == "." else relative
    if table_format == "delta":
        deltalake = _require("deltalake", "delta")
        table = deltalake.DeltaTable(uri, storage_options=dict(storage_options or {}) or None)
        return from_delta(table, filesystem=filesystem), prefix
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
        return {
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
    raise ValueError("this plan was not fitted on a Delta Lake or Iceberg table")


# --- Sorted rewrite of a Delta table, committed like OPTIMIZE --------------------

# Reader features whose files oparq can read and rewrite unchanged.
_DELTA_READER_FEATURES = {"timestampNtz", "v2Checkpoint", "vacuumProtocolCheck",
                          "typeWidening", "typeWidening-preview"}
# Writer features that a plain file rewrite would violate.
_DELTA_BLOCKED_FEATURES = {"deletionVectors", "columnMapping", "rowTracking",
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


@dataclass(frozen=True)
class DeltaRewriteResult:
    location: str
    partitions: tuple[DeltaPartitionRewrite, ...]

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


def _check_delta_protocol(table: Any) -> None:
    protocol = table.protocol()
    reader = set(protocol.reader_features or ())
    writer = set(protocol.writer_features or ())
    mapping = (table.metadata().configuration or {}).get("delta.columnMapping.mode", "none")
    blocked = sorted((reader - _DELTA_READER_FEATURES) | (writer & _DELTA_BLOCKED_FEATURES))
    if protocol.min_reader_version > 3 or blocked or mapping not in (None, "none"):
        detail = ", ".join(blocked) or f"column mapping mode {mapping}"
        raise ValueError(
            f"rewrite_delta does not rewrite tables with {detail}: their files carry "
            "information a plain rewrite would lose. Use OPTIMIZE ... ZORDER BY instead "
            "(delta_optimize_sql, or DeltaTable.optimize.z_order with zorder_columns).")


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
            value = value.astimezone(datetime.timezone.utc).replace(tzinfo=None)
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


def _delta_stats(table: pa.Table) -> str:
    """Exact per-file statistics in the Delta log's JSON form.

    Readers skip files with these bounds, so a wrong bound loses rows.
    Bounds are written only for types whose comparison is unambiguous:
    integers, dates, short strings and UTC timestamps (widened to whole
    milliseconds). Floats are omitted (NaN ordering differs between writers).
    """

    import pyarrow.compute as pc

    minimum: dict[str, Any] = {}
    maximum: dict[str, Any] = {}
    nulls: dict[str, int] = {}
    for name, column in zip(table.column_names, table.columns):
        kind = column.type
        if pa.types.is_nested(kind):
            continue
        nulls[name] = column.null_count
        if column.null_count == len(column):
            continue
        signed = pa.types.is_integer(kind) and pa.types.is_signed_integer(kind)
        utc = pa.types.is_timestamp(kind) and kind.tz in ("UTC", "+00:00", "Etc/UTC")
        text = pa.types.is_string(kind) or pa.types.is_large_string(kind)
        if not (signed or utc or text or pa.types.is_date32(kind)):
            continue
        bounds = pc.min_max(column)
        low, high = bounds["min"], bounds["max"]
        if utc:
            minimum[name], maximum[name] = (_milliseconds(low, ceiling=False),
                                            _milliseconds(high, ceiling=True))
            continue
        low, high = low.as_py(), high.as_py()
        if text and max(len(low), len(high)) > _STATS_STRING_LIMIT:
            continue
        if pa.types.is_date32(kind):
            low, high = low.isoformat(), high.isoformat()
        minimum[name], maximum[name] = low, high
    return json.dumps({"numRecords": table.num_rows, "minValues": minimum,
                       "maxValues": maximum, "nullCount": nulls}, separators=(",", ":"))


def _matches(partition: Mapping[str, str | None],
             selections: Sequence[Mapping[str, str | None]] | None) -> bool:
    if selections is None:
        return True
    return any(all(partition.get(key) == value for key, value in selection.items())
               for selection in selections)


def _already_sorted(source: TableSource, paths: Sequence[str], plan: RewritePlan) -> bool:
    """Whether every file was written by oparq with this plan's keys."""

    import pyarrow.parquet as pq

    for path in paths:
        metadata = pq.read_metadata(path, filesystem=source.filesystem).metadata or {}
        try:
            recorded = json.loads(metadata[_PLAN_METADATA])
        except (KeyError, ValueError):
            return False
        if (list(recorded.get("sort_keys", ())) != list(plan.sort_keys)
                or recorded.get("null_placement", "at_end") != plan.null_placement):
            return False
    return True


def rewrite_delta(
    table: Any, plan: RewritePlan, *,
    partitions: Sequence[Mapping[str, str | None]] | None = None,
    target_file_size: int | str = "512MiB",
    compression: Any = None, compression_level: Any = None,
    row_group_size: int | None = None,
    storage_options: Mapping[str, str] | None = None,
    filesystem: fs.FileSystem | None = None,
    max_attempts: int = 5,
    force: bool = False,
) -> DeltaRewriteResult:
    """Sort a Delta table's files by ``plan``, committed like ``OPTIMIZE``.

    For each partition (one at a time, in memory), the live files are read,
    sorted by the plan, written beside them as files of about
    ``target_file_size``, and swapped in by a delta-rs transaction that
    removes exactly the files read and marks the change as a rewrite
    (``dataChange=false``), so streaming readers and change data feed ignore
    it. Each partition is its own commit, so an interrupted run keeps the
    partitions already done; a rerun skips files oparq already wrote with
    these keys (``force`` rewrites them anyway).

    The commit is optimistic: before committing, the table is reloaded and
    every file read must still be live; the commit then fails rather than
    applying on top of a concurrent change, and is retried up to
    ``max_attempts`` times. A concurrent append is kept; a concurrent
    delete, update or compaction of the same files aborts the partition and
    removes the files written for it.

    ``partitions`` selects partitions by their log values, e.g.
    ``[{"day": "2024-01-01"}]`` (``None`` for a null value). Codec and level
    default to the plan's. Tables with deletion vectors, column mapping, row
    tracking or Iceberg compatibility are refused: use ``OPTIMIZE ... ZORDER
    BY`` (``delta_optimize_sql``) for those.
    """

    import math
    import time
    import uuid

    import pyarrow.dataset as ds

    from .io import write

    deltalake = _require("deltalake", "delta")
    transaction = _require("deltalake.transaction", "delta")
    exceptions = _require("deltalake.exceptions", "delta")
    if not hasattr(transaction, "RemoveAction"):
        raise ImportError("rewrite_delta needs deltalake 1.6.4 or later: "
                          "pip install -U 'oparq[delta]'")
    keys = _keys(plan)
    if max_attempts <= 0:
        raise ValueError("max_attempts must be positive")
    target_bytes = parse_size(target_file_size)
    if not isinstance(table, deltalake.DeltaTable):
        table = deltalake.DeltaTable(str(table), storage_options=dict(storage_options or {}) or None)
    _check_delta_protocol(table)
    source = from_delta(table, filesystem=filesystem)
    partition_columns = list(source.partition_columns)
    schema = pa.schema(table.schema().to_arrow())
    data_schema = pa.schema([field for field in schema if field.name not in partition_columns])
    missing = sorted(set(keys) - set(data_schema.names))
    if missing:
        raise ValueError(f"plan keys are not data columns of this table: {missing}")
    actions = pa.table(table.get_add_actions(flatten=True)).to_pylist()
    raw_partitions = {frozenset(item.items()) for item in table.partitions()} if partition_columns else {frozenset()}
    groups: dict[frozenset, list[tuple[str, str, int]]] = {}
    for action, path in zip(actions, source.files):
        values = frozenset((name, _delta_partition_string(action.get(f"partition.{name}")))
                           for name in partition_columns)
        if values not in raw_partitions:
            raise ValueError(f"cannot reproduce the log's partition values for {action['path']}")
        groups.setdefault(values, []).append((action["path"], path, action["size_bytes"]))
    settings = {"compression": plan.compression if compression is None else compression,
                "compression_level": (plan.compression_level if compression_level is None
                                      else compression_level)}
    results = []
    for values in sorted(groups, key=lambda item: sorted((k, v or "") for k, v in item)):
        partition = dict(values)
        files = groups[values]
        if not _matches(partition, partitions):
            continue
        paths = [path for _, path, _ in files]
        before = sum(size for _, _, size in files)
        if not force and _already_sorted(source, paths, plan):
            results.append(DeltaPartitionRewrite(partition, 0, 0, before, before, 0, None, True))
            continue
        rows = ds.dataset(paths, schema=data_schema, filesystem=source.filesystem,
                          format="parquet").to_table()
        ordered = sort_rows(rows, plan)
        count = max(1, min(math.ceil(before / target_bytes), ordered.num_rows or 1))
        step = math.ceil(ordered.num_rows / count) if ordered.num_rows else 0
        directory = posixpath.dirname(files[0][0])
        written: list[tuple[str, str, int, pa.Table]] = []
        committing = False
        try:
            for start in range(0, max(ordered.num_rows, 1), max(step, 1)):
                piece = ordered.slice(start, step) if step else ordered
                name = f"part-{uuid.uuid4().hex}-oparq.parquet"
                raw = f"{directory}/{name}" if directory else name
                target = posixpath.join(source.root, unquote(raw))
                # The slice is already in order (a stable re-sort keeps it); the
                # file records the plan, so a rerun can skip it.
                result = write(piece, target, filesystem=source.filesystem,
                               plan=_bind(plan, piece), row_group_size=row_group_size,
                               **settings)
                written.append((raw, target, result.file_size, piece))
            now = int(time.time() * 1000)
            partition_values = {key: value for key, value in partition.items()}
            # Actions take decoded paths; delta-rs encodes them in the log.
            commit = [transaction.AddAction(unquote(raw), size, partition_values, now, False,
                                            _delta_stats(piece))
                      for raw, _, size, piece in written]
            commit += [transaction.RemoveAction(unquote(raw), False, now, size, partition_values)
                       for raw, _, size in files]
            removed = {raw for raw, _, _ in files}
            properties = deltalake.CommitProperties(
                max_commit_retries=0,
                custom_metadata={"oparq.operation": "sorted rewrite",
                                 "oparq.sort_keys": json.dumps(list(keys))})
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
        results.append(DeltaPartitionRewrite(
            partition, len(files), len(written), before, sum(size for _, _, size, _ in written),
            ordered.num_rows, table.version()))
    return DeltaRewriteResult(source.location, tuple(results))


__all__ = [
    "DeltaPartitionRewrite", "DeltaRewriteResult", "TableFormatError", "TableSource",
    "apply_iceberg_sort_order", "delta_optimize_sql", "from_delta", "rewrite_delta", "sort_rows",
    "from_iceberg", "iceberg_rewrite_sql", "iceberg_sort_order", "iceberg_write_order_sql",
    "open_table", "table_commands", "table_inventory", "zorder_columns",
]
