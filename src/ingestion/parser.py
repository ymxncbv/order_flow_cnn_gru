"""Parses a Binance aggTrades CSV into a lossless pyarrow Table matching schema.BRONZE_SCHEMA.

No validation-based row filtering happens here (FR-A): a row that is structurally parseable
goes to Bronze unconditionally, including exact and conflicting duplicate agg_trade_ids -
deduplication and conflict resolution belong to a derived canonical view (Milestone 2), not
the raw-to-Bronze step. A row that cannot be parsed into the expected types is a fatal error
for the whole file (the ingestion fails and the source ZIP is retained for diagnosis), not a
silently dropped row.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv

from src.ingestion.schema import (
    BRONZE_SCHEMA,
    PARSER_VERSION,
    PRICE_QUANTITY_DECIMAL,
    SCHEMA_VERSION,
    SOURCE_FIELDS,
)

_STAGING_TYPES = {
    "agg_trade_id": pa.int64(),
    "price": pa.string(),       # parsed as string first so no float rounding ever occurs
    "quantity": pa.string(),
    "first_trade_id": pa.int64(),
    "last_trade_id": pa.int64(),
    "transact_time_ms": pa.int64(),
    "is_buyer_maker": pa.string(),  # normalized to bool explicitly below (case-insensitive)
}

_TRUE_STRINGS = {"true", "1"}
_FALSE_STRINGS = {"false", "0"}


class AggTradeParseError(RuntimeError):
    """Raised when the CSV cannot be parsed into the expected 7-field schema at all -
    a fatal condition for the whole file, per FR-A (no silent per-row rejection)."""


@dataclass
class ParsedFile:
    table: pa.Table  # matches BRONZE_SCHEMA
    header_was_present: bool
    source_data_row_count: int
    exact_duplicate_count: int
    conflicting_duplicate_count: int


def detect_header(first_line: str) -> bool:
    """Header detection is based on the first row's first field, not a hard-coded
    assumption (systemplan.txt 4.2): if it parses as an integer, there is no header."""
    first_field = first_line.split(",", 1)[0].strip()
    try:
        int(first_field)
        return False
    except ValueError:
        return True


def _normalize_bool_column(str_array: pa.Array) -> pa.Array:
    values = str_array.to_pylist()
    out = []
    for v in values:
        if v is None:
            raise AggTradeParseError("is_buyer_maker value is null")
        low = v.strip().lower()
        if low in _TRUE_STRINGS:
            out.append(True)
        elif low in _FALSE_STRINGS:
            out.append(False)
        else:
            raise AggTradeParseError(f"unrecognized is_buyer_maker value: {v!r}")
    return pa.array(out, type=pa.bool_())


def _count_duplicates(staging_table: pa.Table) -> tuple[int, int]:
    """Diagnostic-only counts (FR-A manifest fields), computed without dropping any row.

    exact_duplicate_count: rows that are byte-for-byte identical (all 7 source fields) to an
    earlier row sharing the same agg_trade_id.
    conflicting_duplicate_count: rows whose agg_trade_id has more than one distinct row-variant
    (i.e. same id, different field values) - every row in such a group counts, since there is
    no well-defined "original" to exclude. Both counts are exact, computed via two group_bys:
    first collapse to distinct (id, ...fields) combinations, then regroup those by id alone to
    see how many rows and how many distinct variants each id has.

    Stays in vectorized pyarrow compute throughout (pc.filter/pc.sum), never materializing a
    Python list of the per-group counts - for real data, where duplicates are rare, the
    "distinct combinations" table is nearly as large as the input (tens of millions of rows
    for a full month), and converting a column that size via `.to_pylist()` is slow *and* holds
    the GIL long enough to stall other threads (observed in practice: it stalled the
    orchestrator's heartbeat-pinger thread long enough to risk a false STALE detection during
    Milestone 1 verification against the real BTCUSDT 2021-06 archive, ~103M rows).
    """
    full_groups = staging_table.group_by(SOURCE_FIELDS).aggregate([("agg_trade_id", "count")])
    full_count_col = full_groups.column("agg_trade_id_count")
    # exact duplicates: for each distinct full-row combination seen more than once, every
    # occurrence beyond the first is an exact duplicate of an earlier row.
    dup_counts = pc.filter(full_count_col, pc.greater(full_count_col, 1))
    exact_duplicate_count = pc.sum(pc.subtract(dup_counts, 1)).as_py() or 0

    id_summary = full_groups.group_by(["agg_trade_id"]).aggregate([
        ("agg_trade_id_count", "sum"),
        ("agg_trade_id_count", "count"),
    ])
    variant_counts = id_summary.column("agg_trade_id_count_count")
    row_totals = id_summary.column("agg_trade_id_count_sum")
    conflicting_mask = pc.greater(variant_counts, 1)
    conflicting_duplicate_count = pc.sum(pc.filter(row_totals, conflicting_mask)).as_py() or 0
    return exact_duplicate_count, conflicting_duplicate_count


def parse_aggtrades_csv(csv_path: str, source_archive_filename: str,
                         source_archive_sha256: str) -> ParsedFile:
    with open(csv_path, "r") as f:
        first_line = f.readline()
    if not first_line:
        raise AggTradeParseError(f"{csv_path} is empty")
    header_present = detect_header(first_line)

    read_options = pcsv.ReadOptions(column_names=SOURCE_FIELDS, skip_rows=1 if header_present else 0)
    convert_options = pcsv.ConvertOptions(column_types=_STAGING_TYPES, strings_can_be_null=False)
    try:
        staging = pcsv.read_csv(csv_path, read_options=read_options, convert_options=convert_options)
    except pa.lib.ArrowInvalid as exc:
        raise AggTradeParseError(f"failed to parse {csv_path}: {exc}") from exc

    row_count = staging.num_rows
    if row_count == 0:
        raise AggTradeParseError(f"{csv_path} contains no data rows")

    try:
        price = pc.cast(staging.column("price"), PRICE_QUANTITY_DECIMAL)
        quantity = pc.cast(staging.column("quantity"), PRICE_QUANTITY_DECIMAL)
        is_buyer_maker = _normalize_bool_column(staging.column("is_buyer_maker"))
    except (pa.lib.ArrowInvalid, AggTradeParseError) as exc:
        raise AggTradeParseError(f"failed to type-convert rows in {csv_path}: {exc}") from exc

    exact_dup, conflicting_dup = _count_duplicates(staging)

    n = row_count
    ingestion_time = pa.array([dt.datetime.utcnow()] * n, type=pa.timestamp("us"))
    bronze_table = pa.table({
        "agg_trade_id": staging.column("agg_trade_id"),
        "price": price,
        "quantity": quantity,
        "first_trade_id": staging.column("first_trade_id"),
        "last_trade_id": staging.column("last_trade_id"),
        "transact_time_ms": staging.column("transact_time_ms"),
        "is_buyer_maker": is_buyer_maker,
        "source_archive_filename": pa.array([source_archive_filename] * n, type=pa.string()),
        "source_archive_sha256": pa.array([source_archive_sha256] * n, type=pa.string()),
        "source_row_number": pa.array(list(range(1, n + 1)), type=pa.int64()),
        "source_schema_version": pa.array([SCHEMA_VERSION] * n, type=pa.string()),
        "parser_version": pa.array([PARSER_VERSION] * n, type=pa.string()),
        "header_was_present": pa.array([header_present] * n, type=pa.bool_()),
        "ingestion_time_utc": ingestion_time,
    }).cast(BRONZE_SCHEMA)

    return ParsedFile(
        table=bronze_table,
        header_was_present=header_present,
        source_data_row_count=row_count,
        exact_duplicate_count=exact_dup,
        conflicting_duplicate_count=conflicting_dup,
    )
