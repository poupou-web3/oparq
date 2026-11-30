"""Rewrite local/cloud file trees with a fixed plan and unchanged partitions."""

from __future__ import annotations

import hashlib
import json
import posixpath
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as fs
import pyarrow.parquet as pq

from .execution import (
    CHECKPOINT_DIRECTORY, TASK_OVERHEAD_BYTES, CheckpointStore, Prefetcher, Task, in_shard, parse_shard,
    parse_size, resolve_budget, resolve_workers, run_tasks, stale_temporaries,
)
from .models import DatasetRewriteResult, RewritePlan, SortPlan, WriteResult
from .compaction import DEFAULT_TARGET_FILE_SIZE, TARGET_TOLERANCE, rewrite_partitions
from .sorting import unreorderable_columns
from .storage import (
    ParquetInventory, check_destination, compression_metadata, copy_file, hidden_sibling,
    inspect_compression,
    inventory_parquet, read_footers, read_parquet_source, resolve_compression,
    resolve_location, source_index_options,
)


_WRITER_OPTIONS = {
    "use_dictionary", "write_statistics", "write_page_index", "data_page_size",
    "data_page_version", "version", "dictionary_pagesize_limit", "write_batch_size",
    "column_encoding", "use_byte_stream_split", "bloom_filter_options",
}


def _preserves_writer_settings(compression: Any, compression_level: Any,
                               row_group_size: int | None, options: dict[str, Any]) -> bool:
    return (compression == "preserve" and compression_level == "preserve"
            and row_group_size is None and not _WRITER_OPTIONS.intersection(options))


def _file_manifest(manifest: dict[str, Any] | None, relative_path: str) -> dict[str, Any] | None:
    """Resolve tree-relative overrides before examining a single file."""

    if manifest is None:
        return None
    result = {key: value for key, value in manifest.items() if key != "files"}
    result.update(manifest.get("files", {}).get(relative_path, {}))
    return result


def _copy_or_skip(source: str, destination: str, source_fs: fs.FileSystem,
                  destination_fs: fs.FileSystem, plan: SortPlan, overwrite: bool,
                  source_size: int | None = None) -> WriteResult:
    same = source_fs.equals(destination_fs) and source == destination
    started = perf_counter()
    if not same:
        copy_file(source, destination, source_filesystem=source_fs,
                  destination_filesystem=destination_fs, overwrite=overwrite)
    if source_size is None:
        source_size = source_fs.get_file_info(source).size
    return WriteResult(
        path=destination, file_size=source_size, plan=plan,
        planning_seconds=0.0, sort_seconds=0.0,
        write_seconds=0.0 if same else perf_counter() - started,
        permutation_seconds=0.0, gathering_seconds=0.0,
        action="skipped" if same else "copied",
    )


def _finish_candidate(result: WriteResult, source: str, destination: str,
                      source_fs: fs.FileSystem, destination_fs: fs.FileSystem,
                      overwrite: bool, source_size: int | None = None) -> WriteResult:
    """Publish a smaller candidate, otherwise retain the original bytes."""

    candidate = str(result.path)
    try:
        source_bytes = (source_fs.get_file_info(source).size
                        if source_size is None else source_size)
        if result.file_size >= source_bytes:
            plan = replace(
                result.plan, sort_keys=(), prefix_keys=(),
                note=(f"sorted candidate was {result.file_size:,} bytes versus "
                      f"{source_bytes:,} source bytes; kept original bytes"),
            )
            started = perf_counter()
            destination_fs.delete_file(candidate)
            cleanup_seconds = perf_counter() - started
            fallback = _copy_or_skip(source, destination, source_fs,
                                     destination_fs, plan, overwrite, source_bytes)
            return replace(
                fallback, planning_seconds=result.planning_seconds,
                sort_seconds=result.sort_seconds,
                write_seconds=result.write_seconds + fallback.write_seconds + cleanup_seconds,
                permutation_seconds=result.permutation_seconds,
                gathering_seconds=result.gathering_seconds,
            )
        started = perf_counter()
        destination_fs.move(candidate, destination)
        return replace(result, path=destination,
                       write_seconds=result.write_seconds + perf_counter() - started)
    finally:
        if destination_fs.get_file_info(candidate).type == fs.FileType.File:
            destination_fs.delete_file(candidate)


def _write_stream(schema: pa.Schema, batches: Any, destination: str,
                  destination_fs: fs.FileSystem, plan: SortPlan, settings: Any,
                  row_group_size: int, overwrite: bool, options: dict[str, Any]) -> WriteResult:
    """Write exact row groups, charging upstream fetch work to one engine timer."""

    if row_group_size <= 0:
        raise ValueError("row_group_size must be positive")
    if destination_fs.get_file_info(destination).type != fs.FileType.NotFound and not overwrite:
        raise FileExistsError(destination)
    parent = posixpath.dirname(destination)
    if parent:
        destination_fs.create_dir(parent, recursive=True)
    temporary = hidden_sibling(destination, f"oparq-{uuid.uuid4().hex}.tmp")
    metadata = dict(schema.metadata or {})
    metadata[b"oparq.sort_plan"] = json.dumps(plan.as_dict(include_profiles=False)).encode()
    metadata[b"oparq.compression"] = compression_metadata(settings.compression, settings.compression_level)
    schema = schema.with_metadata(metadata)
    sorting_columns = (
        pq.SortingColumn.from_ordering(schema, plan.sort_order, null_placement=plan.null_placement)
        if plan.sorting_keys else None
    )
    writing = 0.0
    fetching = 0.0
    total_rows = 0
    pending: list[pa.RecordBatch] = []
    pending_rows = 0
    stream = None
    writer = None
    try:
        started = perf_counter()
        stream = destination_fs.open_output_stream(temporary)
        writer = pq.ParquetWriter(stream, schema, sorting_columns=sorting_columns,
                                 **settings.writer_options(), **options)
        writing += perf_counter() - started
        iterator = iter(batches)
        while True:
            started = perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                fetching += perf_counter() - started
                break
            fetching += perf_counter() - started
            pending.append(batch)
            pending_rows += batch.num_rows
            total_rows += batch.num_rows
            if pending_rows >= row_group_size:
                table = pa.Table.from_batches(pending, schema=schema)
                while table.num_rows >= row_group_size:
                    started = perf_counter()
                    writer.write_table(table.slice(0, row_group_size), row_group_size=row_group_size)
                    writing += perf_counter() - started
                    table = table.slice(row_group_size)
                pending = table.to_batches()
                pending_rows = table.num_rows
        if pending:
            started = perf_counter()
            writer.write_table(pa.Table.from_batches(pending, schema=schema), row_group_size=row_group_size)
            writing += perf_counter() - started
        if total_rows != plan.total_rows:
            raise RuntimeError(f"source changed during rewrite: expected {plan.total_rows} rows, received {total_rows}")
        started = perf_counter()
        writer.close()
        writer = None
        stream.close()
        destination_fs.move(temporary, destination)
        writing += perf_counter() - started
    finally:
        if writer is not None:
            writer.close()
        if stream is not None and not stream.closed:
            stream.close()
        if destination_fs.get_file_info(temporary).type == fs.FileType.File:
            destination_fs.delete_file(temporary)
    return WriteResult(path=destination, file_size=destination_fs.get_file_info(destination).size,
                       plan=plan, planning_seconds=0.0, sort_seconds=fetching,
                       write_seconds=writing)


def _single_file(filesystem: fs.FileSystem, path: str) -> ParquetInventory:
    """Inventory of one known file, without another existence request."""

    return ParquetInventory(filesystem, path, (path,), False)


def rewrite_file(
    source: str | Path, destination: str | Path, *,
    plan: RewritePlan | SortPlan | None = None,
    source_filesystem: fs.FileSystem | None = None,
    destination_filesystem: fs.FileSystem | None = None,
    compression: Any = "preserve", compression_level: Any = "preserve",
    compression_manifest: dict[str, Any] | None = None,
    skip_unchanged: bool = True, overwrite: bool = False,
    engine: str = "arrow", row_group_size: int | None = None,
    temp_directory: str | Path | None = None,
    memory_limit: str = "6GB", max_temp_directory_size: str = "18GB",
    footer: pq.FileMetaData | None = None, source_size: int | None = None,
    **options: Any,
) -> WriteResult:
    """Rewrite one file, or retain original bytes when sorting cannot help.

    A no-sort plan with preserved writer settings does not decode/re-encode
    the source. At a different destination it is copied; in place it is skipped.
    With preserved settings and no mandatory prefix, a sorted candidate is
    published only when it is smaller than the source. ``skip_unchanged=False``
    disables both guards; explicit writer changes and mandatory prefixes are
    honored even if the output grows.
    DuckDB supports natural fixed plans and may spill locally during sorting.
    ``footer`` and ``source_size`` may pass metadata the caller already read
    from the same, unchanged source object, saving remote requests.
    """

    from .io import write

    observe = options.pop("_observe", None)
    # Bytes of this exact source object, already downloaded by a prefetcher.
    prefetched = options.pop("_source_buffer", None)
    if engine not in {"arrow", "duckdb"}:
        raise ValueError("engine must be 'arrow' or 'duckdb'")
    origin = resolve_location(source, source_filesystem)
    target = resolve_location(destination, destination_filesystem)
    if footer is None:
        footer = pq.read_metadata(origin.path, filesystem=origin.filesystem)
    schema = footer.schema.to_arrow_schema()
    empty = pa.Table.from_batches([], schema=schema)
    bound = plan.for_table(empty) if isinstance(plan, RewritePlan) else plan
    if bound is not None:
        bound = replace(bound, total_rows=footer.num_rows)
    blocked = unreorderable_columns(schema) if engine == "arrow" and bound and bound.sort_keys else []
    if blocked and bound is not None:
        if bound.prefix_keys:
            raise ValueError(f"cannot sort by the required prefix: Arrow cannot reorder {blocked}")
        # Rows move as a unit, so the Arrow engine keeps this file's order.
        bound = replace(bound, sort_keys=(), note=f"input order kept: Arrow cannot reorder {blocked}")
    unchanged_settings = _preserves_writer_settings(compression, compression_level,
                                                    row_group_size, options)
    if bound is not None and not bound.sort_keys and skip_unchanged and unchanged_settings:
        return _copy_or_skip(origin.path, target.path, origin.filesystem, target.filesystem,
                             bound, overwrite, source_size)
    target_info = target.filesystem.get_file_info(target.path)
    if bound is not None and target_info.type != fs.FileType.NotFound:
        if target_info.type != fs.FileType.File or not overwrite:
            raise FileExistsError(f"output already exists: {destination}")
    settings = resolve_compression(
        inspect_compression(_single_file(origin.filesystem, origin.path), manifest=compression_manifest,
                            footers={origin.path: footer}),
        compression=compression, compression_level=compression_level,
    )
    # Rebuild the source's page index and bloom filters for the new row order
    # unless the caller chose these writer options explicitly.
    group_rows = min(row_group_size or 1_048_576, max(1, footer.num_rows))
    index_options = {key: value for key, value in
                     source_index_options([footer], output_group_rows=group_rows).items()
                     if key not in options}
    if engine == "arrow":
        table = (read_parquet_source(origin.path, origin.filesystem,
                                     ignore_table_metadata=True) if prefetched is None
                 else pq.read_table(pa.BufferReader(prefetched)))
        del prefetched
        if observe is not None:
            observe(table)
        planning_seconds = 0.0
        if bound is None:
            from .planning import plan_sort
            plan_options = {key: value for key, value in options.items() if key in {
                "algorithm", "prefix", "include", "exclude", "sample_rows", "run_sample_rows",
                "trial_sample_rows", "max_sort_columns", "candidate_pool_size", "fast_candidate_count",
                "max_trial_evaluations", "min_run_improvement", "min_trial_improvement", "detect_json",
                "null_placement", "sort_backend", "full",
            }}
            started = perf_counter()
            bound = plan_sort(table, trial_compression=settings.compression,
                              trial_compression_level=settings.compression_level, **plan_options)
            planning_seconds = perf_counter() - started
            if not bound.sort_keys and skip_unchanged and unchanged_settings:
                return replace(_copy_or_skip(origin.path, target.path, origin.filesystem,
                                              target.filesystem, bound, overwrite, source_size),
                               planning_seconds=planning_seconds)
        target_info = target.filesystem.get_file_info(target.path)
        if target_info.type != fs.FileType.NotFound:
            if target_info.type != fs.FileType.File or not overwrite:
                raise FileExistsError(f"output already exists: {destination}")
        guarded = skip_unchanged and unchanged_settings and not bound.prefix_keys
        output = (hidden_sibling(target.path, f"oparq-candidate-{uuid.uuid4().hex}.parquet")
                  if guarded else target.path)
        try:
            result = write(table, output, filesystem=target.filesystem, plan=bound,
                           overwrite=overwrite if not guarded else False,
                           row_group_size=row_group_size,
                           **settings.writer_options(), **index_options, **options)
            result = replace(result, planning_seconds=result.planning_seconds + planning_seconds)
            return (_finish_candidate(result, origin.path, target.path, origin.filesystem,
                                       target.filesystem, overwrite, source_size)
                    if guarded else result)
        finally:
            if guarded and target.filesystem.get_file_info(output).type == fs.FileType.File:
                target.filesystem.delete_file(output)
    if bound is None:
        raise ValueError("DuckDB rewrites require a learned plan; call fit_dataset first")
    if bound.value_order != "natural":
        raise ValueError("DuckDB currently supports natural-order learned plans; use engine='arrow' for frequency")
    from .engines import duckdb_sorted_batches

    if prefetched is None:
        source_batches = ds.dataset([origin.path], filesystem=origin.filesystem,
                                    format="parquet").scanner(batch_size=262_144).to_batches()
    else:
        source_batches = pq.ParquetFile(pa.BufferReader(prefetched)).iter_batches(batch_size=262_144)
    writer_options = {**index_options,
                      **{key: value for key, value in options.items() if key in _WRITER_OPTIONS}}
    guarded = skip_unchanged and unchanged_settings and not bound.prefix_keys
    output = (hidden_sibling(target.path, f"oparq-candidate-{uuid.uuid4().hex}.parquet")
              if guarded else target.path)
    try:
        with tempfile.TemporaryDirectory(prefix="oparq-spill-", dir=temp_directory) as spill:
            started = perf_counter()
            with duckdb_sorted_batches(schema, source_batches, bound.sort_keys,
                                       temp_directory=spill, memory_limit=memory_limit,
                                       max_temp_directory_size=max_temp_directory_size,
                                       null_placement=bound.null_placement) as batches:
                initial_sort = perf_counter() - started
                result = _write_stream(schema, batches, output, target.filesystem, bound,
                                       settings, row_group_size or 1_048_576,
                                       overwrite if not guarded else False, writer_options)
            result = replace(result, sort_seconds=result.sort_seconds + initial_sort)
            return (_finish_candidate(result, origin.path, target.path, origin.filesystem,
                                       target.filesystem, overwrite, source_size)
                    if guarded else result)
    finally:
        if guarded and target.filesystem.get_file_info(output).type == fs.FileType.File:
            target.filesystem.delete_file(output)


def _run_fingerprint(plan: RewritePlan, options: dict[str, Any],
                     file_manifest: dict[str, Any] | None) -> str:
    """Everything that changes a file's output bytes, except the engine.

    Arrow and DuckDB produce the same logical order with the same writer, so
    a run may resume with the other engine without redoing finished files.
    """

    payload = {
        "plan": {name: getattr(plan, name) for name in (
            "sort_keys", "prefix_keys", "value_order", "null_placement", "column_types")},
        "compression": options.get("compression", "preserve"),
        "compression_level": options.get("compression_level", "preserve"),
        "row_group_size": options.get("row_group_size"),
        "skip_unchanged": options.get("skip_unchanged", True),
        "writer": {key: options[key] for key in sorted(_WRITER_OPTIONS.intersection(options))},
        "manifest": file_manifest,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=repr).encode()).hexdigest()


def _source_identity(info: fs.FileInfo) -> dict[str, Any]:
    return {"size": info.size, "mtime_ns": info.mtime_ns}


def _resumed_result(plan: RewritePlan, output: str, marker: dict[str, Any]) -> WriteResult:
    bound = SortPlan(
        requested_algorithm=plan.algorithm, algorithm=plan.algorithm,
        sort_keys=tuple(marker.get("sort_keys", ())),
        prefix_keys=tuple(marker.get("prefix_keys", ())), profiles=(),
        total_rows=int(marker.get("rows", 0)), sampled_rows=plan.sampled_rows,
        value_order=plan.value_order, null_placement=plan.null_placement,
        note=marker.get("note") or "completed by an earlier run; resumed from checkpoint",
    )
    return WriteResult(path=output, file_size=int(marker["output_size"]), plan=bound,
                       planning_seconds=0.0, sort_seconds=0.0, write_seconds=0.0,
                       permutation_seconds=0.0, gathering_seconds=0.0,
                       action=marker["action"], resumed=True)


def _checkpoint_store(checkpoint: Any, target: Any,
                      destination_filesystem: fs.FileSystem | None) -> CheckpointStore | None:
    if checkpoint is False or checkpoint is None:
        return None
    if checkpoint is True:
        return CheckpointStore(target.filesystem, posixpath.join(target.path, CHECKPOINT_DIRECTORY))
    location = resolve_location(checkpoint, destination_filesystem)
    return CheckpointStore(location.filesystem, location.path)


def rewrite_dataset(
    source: str | Path, destination: str | Path, *, plan: RewritePlan,
    source_filesystem: fs.FileSystem | None = None,
    destination_filesystem: fs.FileSystem | None = None,
    workers: int = 1,
    memory_budget: int | str | None = None,
    shard: str | tuple[int, int] | None = None,
    checkpoint: bool | str | Path = True,
    progress: Callable[[Any, int, int], None] | None = None,
    io_threads: int | None = None,
    prefetch: int | None = None,
    scope: str = "file",
    target_file_size: int | str | None = None,
    max_file_size: int | str | None = None,
    ignore_table_metadata: bool = False,
    **options: Any,
) -> DatasetRewriteResult:
    """Reuse one plan per input file, retaining every relative partition path.

    Sorting is global within each physical file. File boundaries and Hive
    directories are preserved; this does not coalesce an entire partition.
    Dataset-level aggregate metadata files are not copied with stale offsets.

    ``workers`` rewrites that many files concurrently (``0``: one per CPU);
    Arrow decoding, sorting and encoding release the GIL, so threads scale.
    ``memory_budget`` (bytes or ``"24GB"``; default 70% of physical or
    container memory) bounds the estimated decoded size of in-flight files.
    ``shard="i/N"`` processes only files whose relative-path hash falls in
    shard ``i`` of ``N``: machines given different ``i`` never overlap.
    ``checkpoint`` (default ``True``: ``<destination>/_oparq/checkpoint``, or
    a path/URI, or ``False``) writes one marker per finished file; a rerun
    skips files whose source, plan, settings and output are unchanged.
    ``progress(result, completed, total)`` is called after each file.
    For remote sources with several workers, Arrow's process-wide I/O thread
    pool is raised to ``io_threads`` (default ``4 * workers``) for the run.
    ``scope="partition"`` instead sorts all files of each leaf directory
    together and writes them as ``part-00000.parquet``... files of about
    ``target_file_size`` (default 512 MiB), each closed before it is predicted
    to cross ``max_file_size`` (default 1.25 x the target); the destination
    must be a new tree, and ``progress`` receives a ``PartitionResult``. See
    ``oparq.compaction``.
    ``prefetch`` downloads that many upcoming source files ahead of the
    workers that decode them (default: ``max(2, workers)`` for remote sources,
    ``0`` for local files), overlapping network transfer with CPU work. Files
    above 16 MiB are fetched as concurrent ranged reads.
    A source or destination inside a Delta Lake, Iceberg or Hudi table raises
    ``TableFormatError``: replacing files the table's metadata lists would
    break it. ``ignore_table_metadata=True`` treats them as plain Parquet.
    """

    inventory = inventory_parquet(source, source_filesystem,
                                  ignore_table_metadata=ignore_table_metadata)
    target = resolve_location(destination, destination_filesystem)
    if not isinstance(plan, RewritePlan):
        raise TypeError("rewrite_dataset requires a reusable RewritePlan")
    engine = options.get("engine", "arrow")
    if engine not in {"arrow", "duckdb"}:
        raise ValueError("engine must be 'arrow' or 'duckdb'")
    if engine == "duckdb" and plan.value_order != "natural":
        raise ValueError("DuckDB currently supports natural-order learned plans; use engine='arrow' for frequency")
    workers = resolve_workers(workers)
    budget = resolve_budget(memory_budget) if workers > 1 else None
    shard = parse_shard(shard)
    if io_threads is not None and io_threads <= 0:
        raise ValueError("io_threads must be positive")
    if prefetch is not None and (isinstance(prefetch, bool) or prefetch < 0):
        raise ValueError("prefetch must be a non-negative number of files")
    if scope not in {"file", "partition"}:
        raise ValueError("scope must be 'file' or 'partition'")
    if (target_file_size is not None or max_file_size is not None) and scope != "partition":
        raise ValueError("target_file_size and max_file_size apply only to scope='partition'")
    target_bytes = (parse_size(target_file_size) if target_file_size is not None
                    else DEFAULT_TARGET_FILE_SIZE)
    max_bytes = (parse_size(max_file_size) if max_file_size is not None
                 else int(TARGET_TOLERANCE * target_bytes))
    if max_bytes < target_bytes:
        raise ValueError("max_file_size must not be smaller than target_file_size")
    if inventory.filesystem.equals(target.filesystem):
        source_root = inventory.root.rstrip("/")
        destination_root = target.path.rstrip("/")
        if destination_root.startswith(source_root + "/"):
            raise ValueError("destination must not be inside the source tree")
    compression = options.get("compression", "preserve")
    compression_level = options.get("compression_level", "preserve")
    preserved = (options.get("skip_unchanged", True)
                 and _preserves_writer_settings(compression, compression_level,
                                                options.get("row_group_size"), options))
    manifest = options.get("compression_manifest")
    overwrite = options.get("overwrite", False)
    source_paths = set(inventory.files)
    same_filesystem = inventory.filesystem.equals(target.filesystem)
    root_info = target.filesystem.get_file_info(target.path)
    if root_info.type not in {fs.FileType.Directory, fs.FileType.NotFound}:
        raise FileExistsError(f"dataset destination is not a directory: {destination}")
    # Ancestors of the destination root are shared by every output: check once.
    parent = posixpath.dirname(target.path.rstrip("/"))
    while parent:
        info = target.filesystem.get_file_info(parent)
        if info.type not in {fs.FileType.Directory, fs.FileType.NotFound}:
            raise FileExistsError(f"output parent is not a directory: {parent}")
        next_parent = posixpath.dirname(parent)
        if next_parent == parent:
            break
        parent = next_parent
    # One listing replaces per-file existence requests for outputs and parents.
    listing = (target.filesystem.get_file_info(fs.FileSelector(target.path, recursive=True))
               if root_info.type == fs.FileType.Directory else [])
    if not ignore_table_metadata:
        check_destination(destination, destination_filesystem, listing=listing)
    existing = {info.path: info for info in listing}
    store = _checkpoint_store(checkpoint, target, destination_filesystem)
    if scope == "partition":
        return rewrite_partitions(
            source=source, destination=destination, inventory=inventory, target=target, plan=plan,
            options=options, engine=engine, workers=workers, budget=budget, shard=shard,
            store=store, listing=listing, existing=existing, preserved=preserved,
            overwrite=overwrite, progress=progress, io_threads=io_threads, prefetch=prefetch,
            target_bytes=target_bytes, max_bytes=max_bytes, run_fingerprint=_run_fingerprint,
            file_manifest=_file_manifest, source_identity=_source_identity,
        )
    files = [file for file in inventory.files if in_shard(inventory.relative_path(file), shard)]
    markers = store.load(inventory.relative_path(file) for file in files) if store else {}

    resumed: dict[str, WriteResult] = {}
    remaining = []
    for file in files:
        relative = inventory.relative_path(file)
        output = posixpath.join(target.path, relative)
        file_manifest = _file_manifest(manifest, relative)
        fingerprint = _run_fingerprint(plan, options, file_manifest)
        identity = _source_identity(inventory.info(file))
        marker = markers.get(relative)
        output_info = existing.get(output)
        if (marker and marker.get("fingerprint") == fingerprint and marker.get("source") == identity
                and output_info is not None and output_info.type == fs.FileType.File
                and output_info.size == marker.get("output_size")):
            resumed[file] = _resumed_result(plan, output, marker)
        else:
            remaining.append((file, relative, output, file_manifest, fingerprint, identity))

    # Validate all schemas, compression provenance and destination paths before
    # publishing anything. A no-sort byte copy does not need encoder provenance.
    footers = read_footers(inventory.filesystem, [item[0] for item in remaining])
    prepared = []
    for (file, relative, output, file_manifest, fingerprint, identity), footer in zip(remaining, footers):
        schema = footer.schema.to_arrow_schema()
        plan.for_table(pa.Table.from_batches([], schema=schema))
        blocked = unreorderable_columns(schema) if engine == "arrow" and plan.sort_keys else []
        if blocked and plan.prefix_keys:
            raise ValueError(f"cannot sort {file} by the required prefix: Arrow cannot reorder {blocked}")
        # A no-key plan, or keys the Arrow engine cannot apply, keeps original bytes.
        copies_original = preserved and (not plan.sort_keys or bool(blocked))
        if engine == "duckdb" and plan.sort_keys:
            from .engines import validate_duckdb_schema
            validate_duckdb_schema(schema)
        same = same_filesystem and file == output
        if same_filesystem and output in source_paths and not same:
            raise ValueError(f"destination would overwrite another source file: {output}")
        output_info = existing.get(output)
        if output_info is not None:
            if output_info.type != fs.FileType.File or (not overwrite and not (same and copies_original)):
                hint = ("; it has no matching checkpoint marker, so pass overwrite=True to replace it"
                        if store and output_info.type == fs.FileType.File else "")
                raise FileExistsError(f"output already exists: {output}{hint}")
        parent = posixpath.dirname(output)
        while parent and parent.startswith(target.path.rstrip("/") + "/"):
            info = existing.get(parent)
            if info is not None and info.type != fs.FileType.Directory:
                raise FileExistsError(f"output parent is not a directory: {parent}")
            parent = posixpath.dirname(parent)
        if not copies_original:
            resolve_compression(
                inspect_compression(_single_file(inventory.filesystem, file),
                                    manifest=file_manifest, footers={file: footer}),
                compression=compression, compression_level=compression_level,
            )
        prepared.append((file, relative, output, file_manifest, fingerprint, identity,
                         footer, copies_original))

    stale = stale_temporaries(listing, [item[2] for item in prepared])
    for path in stale:
        target.filesystem.delete_file(path)

    remote = not isinstance(inventory.filesystem, fs.LocalFileSystem)
    depth = prefetch if prefetch is not None else (max(2, workers) if remote else 0)
    # Download in the order files will start: inventory order when serial,
    # largest first (the scheduler's order for decoding tasks) when parallel.
    ordered = (prepared if workers == 1 or len(prepared) <= 1 else
               [item for _, item in sorted(enumerate(prepared),
                                           key=lambda pair: (-(pair[1][5]["size"] or 0), pair[0]))])
    decode_order = [item[0] for item in ordered if not item[7]]
    prefetcher = (Prefetcher(inventory.filesystem, decode_order, depth=depth,
                             sizes={item[0]: item[5]["size"] for item in prepared})
                  if depth and decode_order else None)

    def run(item: tuple, observe: Callable[[pa.Table], None] | None = None) -> WriteResult:
        file, relative, output, file_manifest, fingerprint, identity, footer, copies_original = item
        file_options = {**options, "compression_manifest": file_manifest}
        if observe is not None:
            file_options["_observe"] = observe
        if prefetcher is not None and not copies_original:
            buffer = prefetcher.take(file)
            if buffer is not None:
                file_options["_source_buffer"] = buffer
        result = rewrite_file(file, output, plan=plan,
                              source_filesystem=inventory.filesystem,
                              destination_filesystem=target.filesystem,
                              footer=footer, source_size=identity["size"], **file_options)
        if store is not None:
            recorded = identity
            if same_filesystem and file == output and result.action == "rewritten":
                # In place, the source is now this output: a rerun must
                # recognize the rewritten object, not the replaced one.
                recorded = _source_identity(target.filesystem.get_file_info(output))
            store.record(relative, {
                "source": recorded, "fingerprint": fingerprint, "action": result.action,
                "output_size": result.file_size, "rows": footer.num_rows,
                "sort_keys": list(result.plan.sort_keys),
                "prefix_keys": list(result.plan.prefix_keys), "note": result.plan.note,
            })
        return result

    total = len(prepared)
    completed = 0
    produced: dict[str, WriteResult] = {}

    def finished(file: str, result: WriteResult) -> None:
        nonlocal completed
        completed += 1
        produced[file] = result
        if progress is not None:
            progress(result, completed, total)

    try:
        _execute(prepared, run, finished, workers=workers, budget=budget, engine=engine,
                 options=options, remote=remote, io_threads=io_threads)
    finally:
        if prefetcher is not None:
            prefetcher.close()
    results = tuple(resumed[file] if file in resumed else produced[file] for file in files)
    return DatasetRewriteResult(str(source), str(destination), results,
                                removed_temporaries=len(stale), shard=shard)


def _execute(prepared: list[tuple], run: Callable, finished: Callable, *, workers: int,
             budget: int | None, engine: str, options: dict[str, Any], remote: bool,
             io_threads: int | None) -> None:
    """Run prepared files serially, or on the memory-bounded thread pool."""

    total = len(prepared)
    if workers == 1 or total <= 1:
        for item in prepared:
            finished(item[0], run(item))
    else:
        tasks = []
        duckdb_estimate = (int(parse_size(options.get("memory_limit", "6GB")) * 1.25)
                           + TASK_OVERHEAD_BYTES)
        def _make_file_runner(entry: Any) -> Callable[[Callable[[pa.Table], None]], WriteResult]:
            return lambda observe: run(entry, observe)
        for index, item in enumerate(prepared):
            footer, copies_original = item[6], item[7]
            kind = "copy" if copies_original else engine
            schema = footer.schema.to_arrow_schema()
            tasks.append(Task(
                index=index, kind=kind, rows=footer.num_rows, size=item[5]["size"] or 0,
                schema_key=tuple((field.name, str(field.type)) for field in schema),
                run=_make_file_runner(item),
                fixed_estimate=duckdb_estimate if kind == "duckdb" else None,
            ))
        previous_io = pa.io_thread_count()
        wanted_io = io_threads or (4 * workers if remote else None)
        if wanted_io and wanted_io > previous_io:
            pa.set_io_thread_count(wanted_io)
        assert budget is not None
        try:
            run_tasks(tasks, workers=workers, budget=budget,
                      on_done=lambda task, result: finished(prepared[task.index][0], result))
        finally:
            if pa.io_thread_count() != previous_io:
                pa.set_io_thread_count(previous_io)
