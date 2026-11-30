"""Command-line interface for oparq."""

from __future__ import annotations

import argparse
import json
import posixpath
from collections.abc import Sequence
from typing import Any
from pathlib import Path
from urllib.parse import urlsplit

from .benchmark import benchmark
from .io import read_parquet, rewrite
from .planning import ALGORITHMS, plan_sort
from .learning import fit_dataset
from .models import RewritePlan, DatasetRewriteResult


def _columns(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _partitions(values: Sequence[str]) -> list[dict[str, Any]] | None:
    if not values:
        return None
    selections: list[dict[str, object]] = []
    for raw in values:
        text = raw.strip()
        if not text:
            raise ValueError("--partitions value must not be empty")
        if text[0] in "[{":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(f"--partitions invalid JSON: {error}") from error
            items = parsed if isinstance(parsed, list) else [parsed]
            if not items or not all(
                isinstance(item, dict) and item and all(isinstance(k, str) and k for k in item)
                for item in items
            ):
                raise ValueError(
                    "--partitions JSON must be a non-empty object or list of non-empty objects"
                )
            selections.extend(items)
        else:
            entry: dict[str, object] = {}
            for pair in text.split(","):
                key, separator, item = pair.partition("=")
                key = key.strip()
                if not separator or not key:
                    raise ValueError(
                        f"--partitions expects KEY=VALUE[,KEY=VALUE...] or JSON, got {raw!r}"
                    )
                entry[key] = item
            selections.append(entry)
    return selections


def _bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{size} B"


def _level(value: str) -> int | str | None:
    if value == "preserve":
        return value
    if value in {"default", "none"}:
        return None
    return int(value)


def _compression_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--compression", default="preserve", help="codec or preserve (default)")
    parser.add_argument("--compression-level", type=_level, default="preserve",
                        help="integer, default, or preserve (requires known source level)")
    parser.add_argument("--compression-manifest", type=Path,
                        help="JSON source codec/level provenance")


def _common(parser: argparse.ArgumentParser, *, select_algorithm: bool = True) -> None:
    if select_algorithm:
        parser.add_argument(
            "--algorithm",
            choices=ALGORITHMS,
            default="auto",
            help="key-selection strategy (default: auto)",
        )
    parser.add_argument(
        "--prefix",
        type=_columns,
        default=[],
        metavar="COL,COL",
        help="fixed leading keys that oparq must preserve",
    )
    parser.add_argument(
        "--include",
        type=_columns,
        metavar="COL,COL",
        help="limit automatically selected candidates",
    )
    parser.add_argument(
        "--exclude",
        type=_columns,
        default=[],
        metavar="COL,COL",
        help="columns that must never become sort keys",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=250_000,
        help="rows used for column profiles; 0 profiles all rows exactly",
    )
    parser.add_argument(
        "--run-sample-rows",
        type=int,
        default=50_000,
        help="rows used by the weighted-run planner",
    )
    parser.add_argument(
        "--trial-sample-rows",
        type=int,
        default=250_000,
        help="rows used by codec-guided planning",
    )
    parser.add_argument(
        "--max-keys",
        type=int,
        default=8,
        help="maximum total sort keys (default: 8)",
    )
    parser.add_argument(
        "--fast-candidates",
        type=int,
        default=4,
        help="candidates tested by fast codec planning (default: 4)",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=24,
        help="maximum codec evaluations during planning (default: 24)",
    )
    parser.add_argument(
        "--sort-backend",
        choices=("auto", "arrow", "rank"),
        default="auto",
        help="sorting implementation (default: auto)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="plan with every row instead of bounded samples (slow, exact)",
    )


def _plan_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "algorithm": getattr(args, "algorithm", "auto"),
        "prefix": args.prefix,
        "include": args.include,
        "exclude": args.exclude,
        "sample_rows": None if args.sample_rows == 0 else args.sample_rows,
        "run_sample_rows": args.run_sample_rows,
        "trial_sample_rows": args.trial_sample_rows,
        "max_sort_columns": args.max_keys,
        "fast_candidate_count": args.fast_candidates,
        "max_trial_evaluations": args.max_trials,
        "sort_backend": args.sort_backend,
        "full": args.full,
    }


def _comparison_settings(
    source: str, manifest: dict[str, Any] | None, compression: Any, level: Any,
) -> tuple[dict[str, Any], str | None]:
    """Writer settings for read-only comparisons; never refuse an unknown source.

    Every compared order, including no sorting, is encoded with the returned
    settings, so savings stay controlled. Only ``preserve`` placeholders are
    replaced: an unknown level by the codec default, then mixed or missing
    source codecs by ZSTD. Explicit values are never overridden.
    """

    from .storage import comparison_compression, inspect_compression

    if compression != "preserve" and level != "preserve":
        return {"compression": compression, "compression_level": level}, None
    settings, note = comparison_compression(inspect_compression(source, manifest=manifest),
                                            compression=compression, compression_level=level)
    return settings.writer_options(), note


def _pairs(values: Sequence[str], flag: str) -> dict[str, str]:
    pairs = {}
    for value in values:
        key, separator, item = value.partition("=")
        if not separator or not key:
            raise ValueError(f"{flag} expects KEY=VALUE, got {value!r}")
        pairs[key] = item
    return pairs


def _print_table_commands(plan: RewritePlan, spark_table: str | None,
                          target_file_size: str | None) -> None:
    from .tables import table_commands

    info = plan.table
    assert info is not None
    name = {"delta": "Delta Lake", "iceberg": "Iceberg", "hudi": "Apache Hudi"}[info["format"]]
    version = {"delta": "version", "iceberg": "snapshot", "hudi": "instant"}[info["format"]]
    print(f"table: {name} {info.get('identifier') or info['location']} "
          f"({version} {info['snapshot']}, {info['files']} live files, {_bytes(info['bytes'])})")
    if info.get("compression_note"):
        print(f"note: {info['compression_note']}")
    try:
        commands = table_commands(plan, table=spark_table, target_file_size=target_file_size)
    except ValueError as error:
        print(f"table maintenance: {error}")
        return
    print("apply with the table's own maintenance (see docs/table-formats.md):")
    for label, command in commands.items():
        print(f"\n# {label}\n{command}")


def _print_progress(result: Any, completed: int, total: int) -> None:
    import sys

    print(f"[{completed}/{total}] {result.action} {_bytes(result.file_size)} {result.path}",
          file=sys.stderr, flush=True)


def _print_table_progress(
    result: Any, completed: int, total: int, *, dry_run: bool = False,
) -> None:
    import sys

    partition = getattr(result, "partition", None) or {}
    label = (
        ",".join(f"{k}={'null' if v is None else v}" for k, v in sorted(partition.items()))
        if partition else "(table)"
    )
    if result.skipped:
        reason = f" ({result.skip_reason})" if getattr(result, "skip_reason", None) else ""
        print(
            f"[{completed}/{total}] skipped{reason} {label} {_bytes(result.bytes_before)}",
            file=sys.stderr, flush=True,
        )
    elif dry_run:
        print(
            f"[{completed}/{total}] would rewrite {label} {_bytes(result.bytes_before)} "
            f"({result.files_removed} files)",
            file=sys.stderr, flush=True,
        )
    else:
        print(
            f"[{completed}/{total}] rewritten {label} "
            f"{_bytes(result.bytes_before)} -> {_bytes(result.bytes_after)}",
            file=sys.stderr, flush=True,
        )


def _describe(settings: dict[str, Any]) -> str:
    import pyarrow as pa

    codec, level = settings["compression"], settings["compression_level"]
    if isinstance(codec, dict) or isinstance(level, dict):
        return f"per-column codecs {codec} levels {level}"
    if level is None and codec not in (None, "none") and pa.Codec.supports_compression_level(codec):
        level = pa.Codec.default_compression_level(codec)
    return f"{codec}" + (f" level {level}" if level is not None else "")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oparq",
        description="Find compression-friendly sort keys and write smaller Parquet files.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="profile data and print selected keys")
    plan.add_argument("source")
    plan.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    _common(plan)
    _compression_options(plan)

    learn = subparsers.add_parser("fit", allow_abbrev=False,
                                 help="learn and save keys for future partition-preserving rewrites")
    learn.add_argument("source")
    learn.add_argument("destination")
    learn.add_argument("--algorithms", type=_columns, default=["codec_fast", "portfolio"])
    learn.add_argument("--sample-files", type=int, default=32,
                       help="training files spread across the inventory (default: 32)")
    learn.add_argument("--sample-method", choices=("row_groups", "head"), default="row_groups",
                       help="window start: a seeded random row group (default) or each file's first row")
    learn.add_argument("--seed", type=int, default=0, help="sampling seed (default: 0)")
    learn.add_argument("--footer-files", type=_nonnegative_int, default=256,
                       help="footers inspected for codec provenance; 0 inspects every file (default: 256)")
    learn.add_argument("--validation-files", type=_nonnegative_int, default=4,
                       help="held-out files checked after fitting; 0 disables (default: 4)")
    learn.add_argument("--validation-rows", type=int, default=100_000,
                       help="rows per held-out window (default: 100000)")
    learn.add_argument("--overwrite", action="store_true")
    table = learn.add_argument_group(
        "tables", "Delta Lake and Iceberg sources: only the current snapshot's files are read")
    table.add_argument("--iceberg-catalog", metavar="NAME",
                       help="load SOURCE as a table identifier (namespace.table) from this "
                            "PyIceberg catalog (configured in .pyiceberg.yaml or environment)")
    table.add_argument("--catalog-property", action="append", default=[], metavar="KEY=VALUE",
                       help="PyIceberg catalog property, e.g. uri=https://... (repeatable)")
    table.add_argument("--storage-option", action="append", default=[], metavar="KEY=VALUE",
                       help="delta-rs storage option (or PyIceberg FileIO property for an "
                            "Iceberg directory), e.g. AWS_REGION=eu-west-1 (repeatable)")
    table.add_argument("--spark-table", metavar="CATALOG.NAMESPACE.TABLE",
                       help="table name used in the printed Spark SQL")
    table.add_argument("--table-target-file-size", metavar="SIZE",
                       help="file size requested in the printed table maintenance")
    _common(learn, select_algorithm=False)
    _compression_options(learn)

    rewrite_parser = subparsers.add_parser(
        "rewrite", help="load, reorder, and rewrite Parquet"
    )
    rewrite_parser.add_argument("source")
    rewrite_parser.add_argument("destination")
    _compression_options(rewrite_parser)
    rewrite_parser.add_argument("--plan", help="saved RewritePlan JSON; skips planning")
    rewrite_parser.add_argument("--engine", choices=("arrow", "duckdb"), default="arrow")
    rewrite_parser.add_argument("--force-rewrite", action="store_true", help="re-encode even when no sort is selected")
    rewrite_parser.add_argument("--memory-limit", default="6GB")
    rewrite_parser.add_argument("--temp-directory")
    rewrite_parser.add_argument("--row-group-size", type=int)
    rewrite_parser.add_argument("--overwrite", action="store_true")
    rewrite_parser.add_argument("--ignore-table-metadata", action="store_true",
                                help="treat files of a Delta Lake, Iceberg or Hudi table as plain "
                                     "Parquet (replacing them breaks the table)")
    tree = rewrite_parser.add_argument_group(
        "tree rewrites", "parallelism, sharding and resume for directory-to-directory rewrites")
    tree.add_argument("--workers", type=_nonnegative_int, default=1,
                      help="files rewritten concurrently: 0 one per CPU (default: 1)")
    tree.add_argument("--memory-budget",
                      help="bound on estimated in-flight decoded bytes, e.g. 24GB "
                           "(default: 70%% of physical or container memory)")
    tree.add_argument("--shard", metavar="INDEX/COUNT",
                      help="process only shard INDEX of COUNT, split by path hash")
    resume = tree.add_mutually_exclusive_group()
    resume.add_argument("--checkpoint", metavar="PATH",
                        help="checkpoint location (default: DESTINATION/_oparq/checkpoint)")
    resume.add_argument("--no-checkpoint", action="store_true",
                        help="do not record or resume finished files")
    tree.add_argument("--progress", action="store_true",
                      help="print one line per finished file (or partition) to stderr")
    tree.add_argument("--scope", choices=("file", "partition"), default="file",
                      help="sort within each file (default), or across all files of each "
                           "leaf directory and rewrite them as fewer files into a new tree")
    tree.add_argument("--target-file-size", metavar="SIZE",
                      help="approximate output file size for --scope partition (default: 512MiB)")
    tree.add_argument("--max-file-size", metavar="SIZE",
                      help="cap for --scope partition: files close before a row group predicted "
                           "to cross it (default: 1.25 x the target)")
    rewrite_parser.add_argument(
        "--in-memory-sort", action="store_true",
        help="materialize the full reordered table instead of gathering row groups",
    )
    rewrite_parser.add_argument(
        "--gather-threads",
        type=_nonnegative_int,
        default=0,
        help="parallel column gathers: 0 auto, 1 serial, or a positive limit",
    )
    _common(rewrite_parser)

    rewrite_table = subparsers.add_parser(
        "rewrite-table", allow_abbrev=False,
        help="rewrite a Delta Lake or Iceberg table in place using a saved plan",
    )
    rewrite_table.add_argument(
        "source",
        help="Delta Lake table path/URI, or Iceberg namespace.table with --iceberg-catalog",
    )
    rewrite_table.add_argument(
        "--plan", required=True, metavar="PATH",
        help="saved RewritePlan JSON from `oparq fit`",
    )
    table_target = rewrite_table.add_argument_group(
        "table connection", "Delta Lake storage options or PyIceberg catalog settings",
    )
    table_target.add_argument(
        "--iceberg-catalog", metavar="NAME",
        help="load SOURCE as a table identifier (namespace.table) from this PyIceberg catalog",
    )
    table_target.add_argument(
        "--catalog-property", action="append", default=[], metavar="KEY=VALUE",
        help="PyIceberg catalog property, e.g. uri=https://... (repeatable)",
    )
    table_target.add_argument(
        "--storage-option", action="append", default=[], metavar="KEY=VALUE",
        help="delta-rs storage option, e.g. AWS_REGION=eu-west-1 (repeatable)",
    )
    sort_order_group = table_target.add_mutually_exclusive_group()
    sort_order_group.add_argument(
        "--update-sort-order", action="store_true",
        help="also update the Iceberg table's default sort order metadata after rewriting",
    )
    sort_order_group.add_argument(
        "--sort-order-only", action="store_true",
        help="only update the Iceberg table's default sort order metadata (no file rewrite)",
    )
    table_exec = rewrite_table.add_argument_group(
        "rewrite execution", "partition selection, target sizing, sorting backend and retries",
    )
    table_exec.add_argument(
        "--partitions", action="append", default=[], metavar="SPEC",
        help="partition filter as KEY=VALUE[,KEY=VALUE...] or JSON object/list (repeatable)",
    )
    table_exec.add_argument(
        "--target-file-size", default="512MiB", metavar="SIZE",
        help="approximate output file size (default: 512MiB)",
    )
    table_exec.add_argument(
        "--max-file-size", default=None, metavar="SIZE",
        help="cap output file size: files close before a row group predicted to cross it "
             "(default: 1.25 x --target-file-size)",
    )
    table_exec.add_argument(
        "--sort-backend", choices=("arrow", "duckdb"), default="arrow",
        help="sorting backend: arrow (in-memory, default) or duckdb (spills to disk)",
    )
    table_exec.add_argument(
        "--workers", type=_nonnegative_int, default=1,
        help="partitions rewritten concurrently: 0 one per CPU (default: 1)",
    )
    table_exec.add_argument(
        "--memory-budget", default=None, metavar="SIZE",
        help="bound on estimated in-flight decoded bytes when --workers > 1 "
             "(default: 70%% of physical or container memory)",
    )
    table_exec.add_argument(
        "--force", action="store_true",
        help="rewrite partitions even when oparq already wrote them with this plan's keys",
    )
    table_exec.add_argument(
        "--allow-growth", action="store_true",
        help="commit rewritten partitions even when output bytes are not smaller than input bytes",
    )
    table_exec.add_argument(
        "--dry-run", action="store_true",
        help="preview affected partitions without writing files, committing, or updating sort order",
    )
    table_exec.add_argument(
        "--progress", action="store_true",
        help="print one line per finished partition to stderr",
    )
    table_exec.add_argument(
        "--shard", metavar="INDEX/COUNT",
        help="process only shard INDEX of COUNT, split by canonical partition key hash",
    )
    table_exec.add_argument(
        "--on-delete-files", choices=("skip", "apply", "error"), default=None,
        help="Iceberg partitions with active delete files: skip (default), apply (position "
             "deletes), or error (requires --iceberg-catalog)",
    )
    table_exec.add_argument(
        "--compression", default=None,
        help="output codec (defaults to the plan's or table's compression)",
    )
    table_exec.add_argument(
        "--compression-level", type=int, default=None,
        help="output codec level (defaults to the plan's or table's level)",
    )
    table_exec.add_argument(
        "--row-group-size", type=int, default=None,
        help="rows per output Parquet row group",
    )
    table_exec.add_argument(
        "--memory-limit", default="6GB",
        help="DuckDB memory limit when --sort-backend duckdb (default: 6GB)",
    )
    table_exec.add_argument(
        "--temp-directory", default=None,
        help="DuckDB spill directory when --sort-backend duckdb",
    )
    table_exec.add_argument(
        "--max-temp-directory-size", default="18GB",
        help="DuckDB spill size cap when --sort-backend duckdb (default: 18GB)",
    )
    table_exec.add_argument(
        "--duckdb-threads", type=_positive_int, default=4,
        help="DuckDB worker threads when --sort-backend duckdb (default: 4)",
    )
    table_exec.add_argument(
        "--max-attempts", type=_positive_int, default=5,
        help="optimistic-commit retry attempts per partition (default: 5)",
    )

    bench = subparsers.add_parser(
        "benchmark", help="controlled same-writer algorithm comparison"
    )
    bench.add_argument("source")
    bench.add_argument(
        "--algorithms",
        type=_columns,
        default=[
            "none",
            "cardinality",
            "weighted",
            "entropy",
            "payload",
            "frequency",
            "portfolio",
            "codec_fast",
            "codec",
            "auto",
        ],
    )
    bench.add_argument("--rows", type=int, default=0, help="0 uses all rows")
    _compression_options(bench)
    bench.add_argument("--row-group-size", type=int)
    bench.add_argument("--sample-rows", type=int, default=250_000)
    bench.add_argument("--run-sample-rows", type=int, default=50_000)
    bench.add_argument("--trial-sample-rows", type=int, default=250_000)
    bench.add_argument("--max-keys", type=int, default=8)
    bench.add_argument("--fast-candidates", type=int, default=4)
    bench.add_argument("--max-trials", type=int, default=24)
    bench.add_argument("--in-memory-sort", action="store_true")
    bench.add_argument(
        "--gather-threads",
        type=_nonnegative_int,
        default=0,
        help="parallel column gathers: 0 auto, 1 serial, or a positive limit",
    )
    bench.add_argument(
        "--sort-backend",
        choices=("auto", "arrow", "rank"),
        default="auto",
    )
    bench.add_argument(
        "--full",
        action="store_true",
        help="plan with every row instead of bounded samples (slow, exact)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _run(parser, args)
    except (OSError, ValueError, TypeError, ImportError, RuntimeError) as error:
        # Missing files, refused overwrites, unknown source levels, concurrent
        # table conflicts and lossy engine conversions are user-actionable:
        # report them without a traceback.
        parser.exit(1, f"{parser.prog}: error: {error}\n")


def _print_table_rewrite_summary(
    label: str, partitions: Sequence[Any], before: int, after: int,
    *, version_label: str, version: int | None,
    shard: tuple[int, int] | None = None, dry_run: bool = False,
) -> None:
    from collections import Counter

    rewritten = sum(1 for item in partitions if not item.skipped)
    skipped_items = [item for item in partitions if item.skipped]
    skipped = len(skipped_items)
    removed = sum(item.files_removed for item in partitions)
    added = sum(item.files_added for item in partitions)
    tags = []
    if dry_run:
        tags.append("dry run")
    if shard is not None:
        tags.append(f"shard {shard[0]}/{shard[1]}")
    suffix = f" ({', '.join(tags)})" if tags else ""
    skip_detail = ""
    if skipped_items:
        reasons = Counter(getattr(item, "skip_reason", None) or "skipped" for item in skipped_items)
        skip_detail = " (" + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())) + ")"
    action_label = "candidates" if dry_run else "rewritten"
    print(f"table: {label}")
    print(
        f"partitions: {len(partitions)}{suffix}; {action_label}={rewritten} "
        f"skipped={skipped}{skip_detail}; files: {removed} -> {added}"
    )
    if before:
        if dry_run:
            print(f"bytes: {_bytes(before)} candidate")
        else:
            print(f"bytes: {_bytes(before)} -> {_bytes(after)} ({after / before - 1:+.1%})")
    if version is not None:
        print(f"{version_label}: {version}")


def _run_rewrite_table(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from .tables import (
        _require,
        apply_iceberg_sort_order,
        iceberg_sort_order,
        rewrite_delta,
        rewrite_iceberg,
    )

    if args.catalog_property and not args.iceberg_catalog:
        parser.error("--catalog-property requires --iceberg-catalog")
    if args.storage_option and args.iceberg_catalog:
        parser.error(
            "--storage-option is for Delta tables; pass PyIceberg FileIO properties "
            "with --catalog-property"
        )
    if (args.sort_order_only or args.update_sort_order) and not args.iceberg_catalog:
        flag = "--sort-order-only" if args.sort_order_only else "--update-sort-order"
        parser.error(f"{flag} requires --iceberg-catalog")
    if args.on_delete_files is not None and not args.iceberg_catalog:
        parser.error("--on-delete-files requires --iceberg-catalog")
    if args.sort_order_only:
        for flag, active in (
            ("--partitions", bool(args.partitions)),
            ("--shard", args.shard is not None),
            ("--dry-run", args.dry_run),
            ("--allow-growth", args.allow_growth),
            ("--progress", args.progress),
            ("--on-delete-files", args.on_delete_files is not None),
            ("--max-file-size", args.max_file_size is not None),
            ("--memory-budget", args.memory_budget is not None),
        ):
            if active:
                parser.error(f"{flag} cannot be used with --sort-order-only")

    plan = RewritePlan.load(args.plan)
    partitions = _partitions(args.partitions)
    storage_options = _pairs(args.storage_option, "--storage-option")
    workers = args.workers
    progress_cb = (
        (lambda item, done, total: _print_table_progress(item, done, total, dry_run=args.dry_run))
        if args.progress else None
    )

    if args.iceberg_catalog:
        catalog = _require("pyiceberg.catalog", "iceberg").load_catalog(
            args.iceberg_catalog,
            **_pairs(args.catalog_property, "--catalog-property"),
        )
        table = catalog.load_table(args.source)
        if args.sort_order_only:
            apply_iceberg_sort_order(table, plan)
            print(f"table: Iceberg {args.source}")
            print(f"sort order: {iceberg_sort_order(plan)}")
            return
        result = rewrite_iceberg(
            table,
            plan,
            partitions=partitions,
            target_file_size=args.target_file_size,
            max_file_size=args.max_file_size,
            compression=args.compression,
            compression_level=args.compression_level,
            row_group_size=args.row_group_size,
            sort_backend=args.sort_backend,
            memory_limit=args.memory_limit,
            temp_directory=args.temp_directory,
            max_temp_directory_size=args.max_temp_directory_size,
            duckdb_threads=args.duckdb_threads,
            workers=workers,
            memory_budget=args.memory_budget,
            max_attempts=args.max_attempts,
            force=args.force,
            allow_growth=args.allow_growth,
            dry_run=args.dry_run,
            progress=progress_cb,
            shard=args.shard,
            update_sort_order=args.update_sort_order,
            on_delete_files=args.on_delete_files or "skip",
        )
        _print_table_rewrite_summary(
            f"Iceberg {args.source} ({result.location})",
            result.partitions,
            result.bytes_before,
            result.bytes_after,
            version_label="snapshot",
            version=result.snapshot_id,
            shard=result.shard,
            dry_run=result.dry_run,
        )
        if args.update_sort_order and not args.dry_run:
            print(f"sort order: {iceberg_sort_order(plan)}")
        return

    scheme = urlsplit(args.source).scheme
    is_remote = bool(scheme and scheme != "file" and len(scheme) > 1)
    if not (is_remote and storage_options):
        import pyarrow.fs as fs
        from .storage import find_table, resolve_location

        location = resolve_location(args.source)
        info = location.filesystem.get_file_info(location.path)
        if info.type == fs.FileType.NotFound:
            raise FileNotFoundError(f"source not found: {args.source}")
        directory = (
            location.path if info.type == fs.FileType.Directory
            else posixpath.dirname(location.path)
        )
        found = find_table(location.filesystem, directory)
        if found is None:
            raise ValueError(
                f"{args.source!r} is not a Delta Lake or Iceberg table; "
                "use `oparq rewrite` for plain Parquet"
            )
        table_format, root = found
        if table_format == "iceberg":
            raise ValueError(
                "rewriting an Iceberg table requires --iceberg-catalog NAME "
                "(a directory StaticTable is read-only)"
            )
        if table_format == "hudi":
            raise ValueError(
                "in-place table rewrites are not supported for Apache Hudi; "
                "use Hudi's run_clustering (see `oparq fit` output or docs/table-formats.md)"
            )
        if table_format != "delta":
            raise ValueError(f"unsupported table format for rewrite-table: {table_format}")
        if directory.rstrip("/") != root.rstrip("/"):
            raise ValueError(
                f"pass the Delta table root ({root}) and use --partitions to rewrite a subset"
            )

    delta_result = rewrite_delta(
        args.source,
        plan,
        partitions=partitions,
        target_file_size=args.target_file_size,
        max_file_size=args.max_file_size,
        compression=args.compression,
        compression_level=args.compression_level,
        row_group_size=args.row_group_size,
        storage_options=storage_options or None,
        sort_backend=args.sort_backend,
        memory_limit=args.memory_limit,
        temp_directory=args.temp_directory,
        max_temp_directory_size=args.max_temp_directory_size,
        duckdb_threads=args.duckdb_threads,
        workers=workers,
        memory_budget=args.memory_budget,
        max_attempts=args.max_attempts,
        force=args.force,
        allow_growth=args.allow_growth,
        dry_run=args.dry_run,
        progress=progress_cb,
        shard=args.shard,
    )
    _print_table_rewrite_summary(
        f"Delta Lake {delta_result.location}",
        delta_result.partitions,
        delta_result.bytes_before,
        delta_result.bytes_after,
        version_label="version",
        version=delta_result.version,
        shard=delta_result.shard,
        dry_run=delta_result.dry_run,
    )


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    manifest = None
    manifest_path = getattr(args, "compression_manifest", None)
    if manifest_path:
        manifest = json.loads(manifest_path.read_text())

    if args.command == "rewrite-table":
        _run_rewrite_table(parser, args)
        return

    if args.command == "fit":
        options = _plan_options(args)
        options.pop("algorithm")
        rows = options.pop("sample_rows")
        if rows is None:
            parser.error("fit requires a bounded positive --sample-rows")
        source: object = args.source
        storage_options = _pairs(args.storage_option, "--storage-option")
        if args.iceberg_catalog:
            from .tables import _require

            catalog = _require("pyiceberg.catalog", "iceberg").load_catalog(args.iceberg_catalog,
                                   **_pairs(args.catalog_property, "--catalog-property"))
            source = catalog.load_table(args.source)
        elif args.catalog_property:
            parser.error("--catalog-property requires --iceberg-catalog")
        result = fit_dataset(
            source, algorithms=args.algorithms, sample_rows=rows, storage_options=storage_options,
            sample_files=args.sample_files, sample_method=args.sample_method, seed=args.seed,
            footer_files=args.footer_files or None, validation_files=args.validation_files,
            validation_rows=args.validation_rows, compression=args.compression,
            compression_level=args.compression_level, compression_manifest=manifest,
            **options,
        )
        result.save(args.destination, overwrite=args.overwrite)
        print(f"saved: {args.destination}")
        print(f"sort keys: {', '.join(result.sort_keys) or 'keep input order'}")
        if result.validation:
            savings = [item["savings"] for item in result.validation]
            print(f"held-out windows: {len(savings)} files, savings vs input order "
                  f"min {min(savings):+.1%} / mean {sum(savings) / len(savings):+.1%} "
                  f"/ max {max(savings):+.1%}")
        elif args.validation_files:
            print("held-out windows: none (every file was used for training)")
        if result.table:
            _print_table_commands(result, args.spark_table, args.table_target_file_size)
        return

    if args.command == "plan":
        settings, note = _comparison_settings(args.source, manifest, args.compression,
                                              args.compression_level)
        table = read_parquet(args.source)
        sort_plan = plan_sort(table, trial_compression=settings["compression"],
                              trial_compression_level=settings["compression_level"],
                              **_plan_options(args))
        if args.json:
            trial = {**settings, "note": note}
            print(json.dumps({**sort_plan.as_dict(), "trial_compression": trial}, indent=2))
            return
        print(sort_plan.explain())
        print(f"trial codec: {_describe(settings)}" + (f" ({note})" if note else ""))
        print("\nselected column profiles:")
        for name in sort_plan.sort_keys:
            profile = sort_plan.profile(name)
            print(
                f"  {name:<30} bytes={_bytes(profile.byte_size):>10} "
                f"sample_ndv={profile.sample_distinct:<10,} "
                f"repeat={profile.repeatability:>6.1%}"
            )
        return

    if args.command == "rewrite":
        options = _plan_options(args) if args.plan is None else {"plan": RewritePlan.load(args.plan)}
        # Execution controls have no effect on a byte-copy decision.
        if args.gather_threads:
            options["gather_threads"] = args.gather_threads
        if args.in_memory_sort:
            options["stream_sort"] = False
        # Tree-only controls are passed only when set, so a single-file
        # rewrite with defaults is unaffected and a misuse is reported.
        if args.workers != 1:
            options["workers"] = args.workers
        if args.memory_budget:
            options["memory_budget"] = args.memory_budget
        if args.shard:
            options["shard"] = args.shard
        if args.no_checkpoint:
            options["checkpoint"] = False
        elif args.checkpoint:
            options["checkpoint"] = args.checkpoint
        if args.progress:
            options["progress"] = _print_progress
        if args.scope != "file":
            options["scope"] = args.scope
        if args.target_file_size:
            options["target_file_size"] = args.target_file_size
        if args.max_file_size:
            options["max_file_size"] = args.max_file_size
        if args.ignore_table_metadata:
            options["ignore_table_metadata"] = True
        result = rewrite(
            args.source,
            args.destination,
            **options,
            compression=args.compression,
            compression_level=args.compression_level,
            compression_manifest=manifest,
            row_group_size=args.row_group_size,
            engine=args.engine, memory_limit=args.memory_limit,
            temp_directory=args.temp_directory, skip_unchanged=not args.force_rewrite,
            overwrite=args.overwrite,
        )
        if isinstance(result, DatasetRewriteResult) and result.partitions:
            shard = f" (shard {result.shard[0]}/{result.shard[1]})" if result.shard else ""
            partitions = result.partitions
            sources = sum(len(item.sources) for item in partitions)
            before = sum(item.source_bytes for item in partitions)
            after = sum(item.file_size for item in partitions)
            print(f"partitions: {len(partitions)}{shard}; source files: {sources} -> "
                  f"output files: {len(result.files)}; "
                  f"compacted={sum(item.action == 'compacted' for item in partitions)} "
                  f"copied={sum(item.action == 'copied' for item in partitions)} "
                  f"resumed={sum(item.resumed for item in partitions)}")
            if before:
                print(f"bytes: {_bytes(before)} -> {_bytes(after)} ({after / before - 1:+.1%})")
            if result.removed_temporaries:
                print(f"removed {result.removed_temporaries} temporary object(s) "
                      "left by an interrupted run")
            print(f"output: {result.destination}")
            return
        if isinstance(result, DatasetRewriteResult):
            shard = f" (shard {result.shard[0]}/{result.shard[1]})" if result.shard else ""
            print(f"files: {len(result.files)}{shard}; rewritten={result.rewritten_files} "
                  f"copied={result.copied_files} skipped={result.skipped_files} "
                  f"resumed={result.resumed_files}")
            if result.removed_temporaries:
                print(f"removed {result.removed_temporaries} temporary object(s) "
                      "left by an interrupted run")
            print(f"output: {result.destination}")
            return
        print(result.plan.explain())
        print(f"output: {result.path}")
        print(f"action: {result.action}")
        print(f"size: {_bytes(result.file_size)}")
        print(f"plan: {result.planning_seconds:.2f}s")
        if result.permutation_seconds is not None:
            print(f"permutation: {result.permutation_seconds:.2f}s")
        if result.gathering_seconds is not None:
            print(f"gather: {result.gathering_seconds:.2f}s")
        print(f"sort: {result.sort_seconds:.2f}s")
        print(f"write: {result.write_seconds:.2f}s")
        return

    if args.command == "benchmark":
        writer_settings, note = _comparison_settings(args.source, manifest, args.compression,
                                                     args.compression_level)
        table = read_parquet(args.source)
        if args.rows:
            if args.rows < 0:
                parser.error("--rows must be non-negative")
            table = table.slice(0, args.rows)
        results = benchmark(
            table,
            algorithms=args.algorithms,
            **writer_settings,
            row_group_size=args.row_group_size,
            sample_rows=None if args.sample_rows == 0 else args.sample_rows,
            run_sample_rows=args.run_sample_rows,
            trial_sample_rows=args.trial_sample_rows,
            max_sort_columns=args.max_keys,
            fast_candidate_count=args.fast_candidates,
            max_trial_evaluations=args.max_trials,
            sort_backend=args.sort_backend,
            full=args.full,
            gather_threads=args.gather_threads,
            stream_sort=not args.in_memory_sort,
        )
        print(f"rows: {table.num_rows:,}")
        print(f"codec: {_describe(writer_settings)}" + (f" ({note})" if note else ""))
        for item in results:
            keys = ",".join(item.sort_keys) or "input order"
            detailed_sort = (
                f"perm={item.permutation_seconds:6.2f}s "
                f"gather={item.gathering_seconds:6.2f}s "
                if item.permutation_seconds is not None
                and item.gathering_seconds is not None
                else ""
            )
            print(
                f"{item.algorithm:<12} {_bytes(item.size_bytes):>10} "
                f"{item.savings_fraction:+7.1%}  "
                f"plan={item.planning_seconds:6.2f}s "
                f"{detailed_sort}"
                f"sort={item.sort_seconds:6.2f}s "
                f"write={item.write_seconds:6.2f}s  {keys}"
            )
        return

    parser.error(f"unsupported command: {args.command}")


if __name__ == "__main__":
    main()
