"""Builds the deduplicated, sorted canonical trade view from Bronze (FR-A: this is the
"derived canonical view" - deduplication and conflict resolution happen here, never at the
Bronze layer, which is a lossless 1:1 copy of the source archive).

Ordering and duplicate rules are systemplan.txt sections 8.1/8.2:
  - sort by (transact_time_ms ascending, agg_trade_id ascending)
  - exact duplicate (same agg_trade_id, all fields identical) -> collapse to one row, log count
  - conflicting duplicate (same agg_trade_id, some field differs) -> fatal error

Production path (iter_canonical_batches) streams Bronze in bounded-size record batches rather
than loading the whole month into memory - a whole-table group_by across ~100M rows (including
two 16-byte decimal128 columns) was observed to exhaust 31GB of RAM during Milestone 2
verification. build_canonical_trades_reference() below is kept as a small-data, whole-table
reference implementation for unit tests only; production jobs must use the streaming path.

Bronze is expected to already be ordered (Binance archives are documented as sequentially
generated); this module verifies that rather than assuming it, and fails explicitly (does not
fall back to an out-of-core external sort) if it is not - see UnsortedBronzeError.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.candles.aggressor import aggressor_sign_column
from src.candles.coverage import UnsortedBronzeError
from src.ingestion.schema import SOURCE_FIELDS


class ConflictingDuplicateError(RuntimeError):
    """Same agg_trade_id, different field values - systemplan.txt 8.2: fatal data-quality error."""


@dataclass
class CanonicalStats:
    input_row_count: int = 0
    canonical_row_count: int = 0
    exact_duplicates_collapsed: int = 0
    conflicting_duplicate_count: int = 0
    first_duplicate_agg_trade_id: int | None = None
    last_duplicate_agg_trade_id: int | None = None
    duplicate_agg_trade_ids_sample: list[int] = field(default_factory=list)


@dataclass
class CanonicalResult:
    """Small-data (reference/test) result: the full table plus stats."""
    table: pa.Table
    stats: CanonicalStats


CANONICAL_OUTPUT_FIELDS = [*SOURCE_FIELDS, "quote_notional", "aggressor_sign"]
_MAX_DUPLICATE_SAMPLE = 10


def _annotate_batch(table: pa.Table) -> pa.Table:
    """Adds quote_notional/aggressor_sign, casting price/quantity to float64 (systemplan.txt
    4.5: candle/profile math is float64; Bronze's decimal128 losslessness is only needed up to
    this point)."""
    price_f64 = pc.cast(table.column("price"), pa.float64())
    quantity_f64 = pc.cast(table.column("quantity"), pa.float64())
    quote_notional = pc.multiply(price_f64, quantity_f64)
    aggressor_sign = aggressor_sign_column(table.column("is_buyer_maker"))
    out = table.set_column(table.schema.get_field_index("price"), "price", price_f64)
    out = out.set_column(out.schema.get_field_index("quantity"), "quantity", quantity_f64)
    out = out.append_column("quote_notional", quote_notional)
    out = out.append_column("aggressor_sign", aggressor_sign)
    return out


def _rows_equal(table: pa.Table, i: int, j: int) -> bool:
    for name in SOURCE_FIELDS:
        a = table.column(name)[i].as_py()
        b = table.column(name)[j].as_py()
        if a != b:
            return False
    return True


def _resolve_groups(working: pa.Table, stats: CanonicalStats,
                     exclude_last_group: bool) -> tuple[pa.Table, pa.Table | None]:
    """Given `working` (already verified sorted by (transact_time_ms, agg_trade_id)), collapses
    contiguous same-agg_trade_id groups. Returns (resolved_rows, held_back_last_group_or_None).
    If exclude_last_group, the final contiguous group is held back (not yet resolved) since it
    might continue into the next incoming batch; the caller re-merges it with new data.
    """
    n = working.num_rows
    if n == 0:
        return working, None

    ids = working.column("agg_trade_id").to_numpy(zero_copy_only=False)
    is_group_start = pa.array(
        [True] + [ids[i] != ids[i - 1] for i in range(1, n)]
    ).to_numpy(zero_copy_only=False)
    group_start_indices = [i for i in range(n) if is_group_start[i]]
    group_start_indices.append(n)  # sentinel end

    held_back = None
    resolved_row_indices: list[int] = []
    num_groups = len(group_start_indices) - 1
    for g in range(num_groups):
        start, end = group_start_indices[g], group_start_indices[g + 1]
        is_last_group = (g == num_groups - 1)
        if is_last_group and exclude_last_group:
            held_back = working.slice(start, end - start)
            break
        if end - start == 1:
            resolved_row_indices.append(start)
        else:
            first_dup_id = int(ids[start])
            all_identical = all(_rows_equal(working, start, k) for k in range(start + 1, end))
            if not all_identical:
                stats.conflicting_duplicate_count += (end - start)
                if len(stats.duplicate_agg_trade_ids_sample) < _MAX_DUPLICATE_SAMPLE:
                    stats.duplicate_agg_trade_ids_sample.append(first_dup_id)
                raise ConflictingDuplicateError(
                    f"agg_trade_id {first_dup_id} has conflicting field values across "
                    f"{end - start} rows (fatal per systemplan.txt 8.2)"
                )
            stats.exact_duplicates_collapsed += (end - start - 1)
            if stats.first_duplicate_agg_trade_id is None:
                stats.first_duplicate_agg_trade_id = first_dup_id
            stats.last_duplicate_agg_trade_id = first_dup_id
            if len(stats.duplicate_agg_trade_ids_sample) < _MAX_DUPLICATE_SAMPLE:
                stats.duplicate_agg_trade_ids_sample.append(first_dup_id)
            resolved_row_indices.append(start)  # keep first occurrence only

    if not resolved_row_indices:
        resolved = working.slice(0, 0)
    else:
        resolved = working.take(pa.array(resolved_row_indices, type=pa.int64()))
    return resolved, held_back


def iter_canonical_batches(
    bronze_path: str,
    batch_size: int = 2_000_000,
    stats: CanonicalStats | None = None,
) -> Iterator[pa.RecordBatch]:
    """Streams Bronze (via pyarrow's own batch reader - bounded memory, no whole-table load),
    verifying (transact_time_ms, agg_trade_id) monotonicity and agg_trade_id global
    non-decrease as it goes, collapsing adjacent exact duplicates and failing fatally on
    conflicting ones or on any ordering violation. Yields cleaned RecordBatches with
    quote_notional/aggressor_sign attached, matching CANONICAL_OUTPUT_FIELDS.

    stats, if provided, is mutated in place with running totals - useful for the caller to
    build an accurate CandleBuildReport without re-scanning.
    """
    if stats is None:
        stats = CanonicalStats()

    parquet_file = pq.ParquetFile(bronze_path)
    pending: pa.Table | None = None
    max_seen_agg_trade_id = -1
    last_key: tuple[int, int] | None = None

    def check_order(table: pa.Table) -> None:
        """Two independent monotonicity checks, both needed:

        1. (transact_time_ms, agg_trade_id) tuple non-decreasing - the documented sort order.
        2. agg_trade_id alone non-decreasing across the ENTIRE stream (not just relative to the
           previous row's time). Check 1 alone cannot catch an id reappearing out of sequence
           at a *later* timestamp (time strictly increasing masks a smaller id at that later
           time, since tuple comparison only looks at id when times are equal) - Binance
           assigns agg_trade_id sequentially, so a regression here indicates corrupted or
           out-of-order data that adjacent-only duplicate detection would otherwise miss.
        """
        nonlocal last_key, max_seen_agg_trade_id
        ts = table.column("transact_time_ms").to_numpy(zero_copy_only=False)
        ids = table.column("agg_trade_id").to_numpy(zero_copy_only=False)
        if len(ts) == 0:
            return
        time_key = ts.astype("int64")
        id_key = ids.astype("int64")

        if last_key is not None and (int(time_key[0]), int(id_key[0])) < last_key:
            raise UnsortedBronzeError(
                f"Bronze is not ordered: row with (time={time_key[0]}, id={id_key[0]}) follows "
                f"(time={last_key[0]}, id={last_key[1]}) out of order"
            )
        decreasing = (time_key[1:] < time_key[:-1]) | (
            (time_key[1:] == time_key[:-1]) & (id_key[1:] < id_key[:-1])
        )
        if decreasing.any():
            bad = int(decreasing.argmax())
            raise UnsortedBronzeError(
                f"Bronze is not ordered within a batch at local row {bad + 1}: "
                f"(time={time_key[bad + 1]}, id={id_key[bad + 1]}) precedes "
                f"(time={time_key[bad]}, id={id_key[bad]})"
            )
        last_key = (int(time_key[-1]), int(id_key[-1]))

        if max_seen_agg_trade_id >= 0 and int(id_key[0]) < max_seen_agg_trade_id:
            raise UnsortedBronzeError(
                f"agg_trade_id is not globally non-decreasing: encountered {id_key[0]} after "
                f"having already seen id {max_seen_agg_trade_id}"
            )
        id_decreasing = id_key[1:] < id_key[:-1]
        if id_decreasing.any():
            bad = int(id_decreasing.argmax())
            raise UnsortedBronzeError(
                f"agg_trade_id is not globally non-decreasing within a batch at local row "
                f"{bad + 1}: id {id_key[bad + 1]} follows id {id_key[bad]}"
            )
        max_seen_agg_trade_id = max(max_seen_agg_trade_id, int(id_key[-1]))

    for record_batch in parquet_file.iter_batches(batch_size=batch_size, columns=SOURCE_FIELDS):
        batch_table = pa.Table.from_batches([record_batch])
        stats.input_row_count += batch_table.num_rows
        check_order(batch_table)

        working = pa.concat_tables([pending, batch_table]) if pending is not None else batch_table
        resolved, pending = _resolve_groups(working, stats, exclude_last_group=True)
        if resolved.num_rows > 0:
            stats.canonical_row_count += resolved.num_rows
            # combine_chunks() guarantees exactly one chunk, so to_batches()[0] is safe and
            # complete - concat_tables/take/filter above can otherwise leave multiple chunks,
            # which would silently truncate output if indexed naively.
            yield _annotate_batch(resolved).combine_chunks().to_batches()[0]

    if pending is not None and pending.num_rows > 0:
        resolved, _ = _resolve_groups(pending, stats, exclude_last_group=False)
        if resolved.num_rows > 0:
            stats.canonical_row_count += resolved.num_rows
            yield _annotate_batch(resolved).combine_chunks().to_batches()[0]


def build_canonical_trades_reference(bronze_table: pa.Table) -> CanonicalResult:
    """Small-data, whole-table reference implementation - unit tests only. Uses the same
    group-by-based dedup approach as the original (pre-streaming) implementation; do not call
    this on a real monthly Bronze partition (see module docstring)."""
    stats = CanonicalStats(input_row_count=bronze_table.num_rows)
    source_cols = bronze_table.select(SOURCE_FIELDS)

    id_counts = source_cols.select(["agg_trade_id"]).group_by(["agg_trade_id"]).aggregate(
        [("agg_trade_id", "count")]
    )
    max_id_count = pc.max(id_counts.column("agg_trade_id_count")).as_py() or 0

    if max_id_count <= 1:
        deduped = source_cols
    else:
        dup_ids = pc.filter(id_counts.column("agg_trade_id"),
                             pc.greater(id_counts.column("agg_trade_id_count"), 1))
        is_dup_row = pc.is_in(source_cols.column("agg_trade_id"), value_set=dup_ids)
        maybe_dup_rows = source_cols.filter(is_dup_row)
        unique_rows = source_cols.filter(pc.invert(is_dup_row))

        distinct_combos = maybe_dup_rows.group_by(SOURCE_FIELDS).aggregate(
            [("agg_trade_id", "count")]
        )
        full_counts = distinct_combos.column("agg_trade_id_count")
        id_summary = distinct_combos.group_by(["agg_trade_id"]).aggregate([
            ("agg_trade_id_count", "sum"), ("agg_trade_id_count", "count"),
        ])
        variant_counts = id_summary.column("agg_trade_id_count_count")
        conflicting_mask = pc.greater(variant_counts, 1)
        if pc.any(conflicting_mask).as_py():
            offending = pc.filter(id_summary.column("agg_trade_id"), conflicting_mask)
            examples = offending.slice(0, _MAX_DUPLICATE_SAMPLE).to_pylist()
            total_conflicting = pc.sum(pc.filter(id_summary.column("agg_trade_id_count_sum"),
                                                  conflicting_mask)).as_py() or 0
            stats.conflicting_duplicate_count = total_conflicting
            stats.duplicate_agg_trade_ids_sample = examples
            raise ConflictingDuplicateError(
                f"{total_conflicting} row(s) across {int(pc.sum(pc.cast(conflicting_mask, pa.int64())).as_py())} "
                f"agg_trade_id(s) have conflicting field values (fatal per systemplan.txt 8.2): "
                f"examples={examples}"
            )

        deduped_dup_subset = distinct_combos.select(SOURCE_FIELDS)
        stats.exact_duplicates_collapsed = maybe_dup_rows.num_rows - deduped_dup_subset.num_rows
        deduped = pa.concat_tables([unique_rows, deduped_dup_subset])

    stats.canonical_row_count = deduped.num_rows
    sorted_table = deduped.sort_by([
        ("transact_time_ms", "ascending"),
        ("agg_trade_id", "ascending"),
    ])
    result_table = _annotate_batch(sorted_table)
    return CanonicalResult(table=result_table, stats=stats)
