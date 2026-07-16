"""Streaming enrichment (systemplan.txt section 10): attaches
candle_start_ms/candle_end_ms/candle_open/relative_bps to every trade in the canonical view.

This is deliberately NOT persisted as a permanent artifact (FR-B): it is fully and
deterministically regenerable from Bronze + the (permanent) candle table, so it lives only in
the ephemeral data/silver/ cache tier, rebuilt on demand for footprint/label building
(Milestone 3+). quote_notional and aggressor_sign are already present on the canonical table
(computed in canonical.py) and simply pass through here.

Uses direct array indexing rather than pyarrow's Table.join: the candle table is a complete,
regularly-spaced grid by construction (candle_builder.py fills every interval, valid or not),
so a trade's candle_open is a simple `(timestamp - grid_start) // interval_ms` index lookup into
a small numpy array - no hash join needed. A real ~103M-row x 8640-row join via Table.join was
observed to exhaust 31GB of RAM during Milestone 2 verification.

The grid-regularity assumption above is validated explicitly (validate_candle_grid), not just
documented - a corrupted or hand-edited candle table must fail loudly here rather than produce
silently-wrong relative_bps.

No final re-sort is performed: canonical.py's streaming output is already ordered by
(transact_time_ms, agg_trade_id), and every operation in this module (append_column, arithmetic)
preserves row order - re-sorting a ~100M-row table a second time would be pure waste.
"""
from __future__ import annotations

from typing import Iterable, Iterator

import numpy as np
import pyarrow as pa

from src.candles.candle_builder import DEFAULT_INTERVAL_MS


class InvalidCandleGridError(RuntimeError):
    """The candle table does not satisfy the regular, gap-free grid contract that direct
    array-index enrichment depends on for correctness."""


class GridMappingError(RuntimeError):
    """A trade mapped to a candle slot whose open price is missing/non-finite/non-positive, or
    produced a non-finite relative_bps - either indicates a corrupted candle table or a trade
    whose timestamp falls outside the candle grid's coverage."""


def validate_candle_grid(candles_table: pa.Table, interval_ms: int = DEFAULT_INTERVAL_MS) -> None:
    if candles_table.num_rows == 0:
        raise InvalidCandleGridError("candle table is empty")

    starts = candles_table.column("candle_start_ms").to_numpy(zero_copy_only=False)
    if starts[0] % interval_ms != 0:
        raise InvalidCandleGridError(
            f"first candle_start_ms {starts[0]} is not aligned to interval_ms {interval_ms}"
        )
    diffs = np.diff(starts)
    if not np.all(diffs == interval_ms):
        bad = int(np.argmax(diffs != interval_ms))
        raise InvalidCandleGridError(
            f"candle grid is not regular at row {bad}: gap of {diffs[bad]}ms "
            f"(expected exactly {interval_ms}ms) - possible duplicate or missing grid row"
        )

    if "candle_end_ms" in candles_table.column_names:
        ends = candles_table.column("candle_end_ms").to_numpy(zero_copy_only=False)
        if not np.all(ends - starts == interval_ms):
            raise InvalidCandleGridError(
                "candle_end_ms - candle_start_ms does not equal interval_ms for every row"
            )


def _validate_open_and_bps(candle_open: np.ndarray, relative_bps: np.ndarray, price: np.ndarray) -> None:
    if not np.all(np.isfinite(candle_open)) or np.any(candle_open <= 0):
        bad = int(np.argmax(~np.isfinite(candle_open) | (candle_open <= 0)))
        raise GridMappingError(
            f"trade at local row {bad} mapped to a non-finite or non-positive candle_open "
            f"({candle_open[bad]}) - the candle table may be corrupted or missing coverage "
            "for this trade's timestamp"
        )
    if not np.all(np.isfinite(relative_bps)):
        bad = int(np.argmax(~np.isfinite(relative_bps)))
        raise GridMappingError(
            f"trade at local row {bad} produced a non-finite relative_bps "
            f"(price={price[bad]}, candle_open={candle_open[bad]})"
        )


def compute_relative_bps(price: np.ndarray | float, candle_open: np.ndarray | float
                          ) -> np.ndarray | float:
    """systemplan.txt section 10's relative_bps formula, factored out so Milestone 9's live
    footprint accumulator (src.live.live_candle_builder) computes it with the exact same one-
    line formula per trade as this batch path does - never a separately-written live version."""
    return 10000.0 * np.log(price / candle_open)


def _map_candle_open(ts: np.ndarray, grid_start: int, open_by_index: np.ndarray,
                      interval_ms: int) -> tuple[np.ndarray, np.ndarray]:
    candle_start_ms = (ts // interval_ms) * interval_ms
    candle_index = (candle_start_ms - grid_start) // interval_ms
    if candle_index.min() < 0 or candle_index.max() >= len(open_by_index):
        raise GridMappingError(
            "a trade's timestamp falls outside the candle grid - candles_table does not "
            "cover this trade stream's full time range"
        )
    return candle_start_ms, open_by_index[candle_index]


def iter_enriched_batches(
    canonical_batches: Iterable[pa.RecordBatch | pa.Table],
    candles_table: pa.Table,
    interval_ms: int = DEFAULT_INTERVAL_MS,
) -> Iterator[pa.RecordBatch]:
    """Streams enrichment over canonical batches with bounded memory: only the small candle
    grid (open prices, one float64 per candle) is held in full; trade-level data is processed
    one batch at a time and never accumulated."""
    validate_candle_grid(candles_table, interval_ms)
    grid_start = candles_table.column("candle_start_ms")[0].as_py()
    open_by_index = candles_table.column("open").to_numpy(zero_copy_only=False)

    for record_batch in canonical_batches:
        table = record_batch if isinstance(record_batch, pa.Table) else pa.Table.from_batches([record_batch])
        if table.num_rows == 0:
            continue

        ts = table.column("transact_time_ms").to_numpy(zero_copy_only=False)
        price = table.column("price").to_numpy(zero_copy_only=False)
        candle_start_ms, candle_open = _map_candle_open(ts, grid_start, open_by_index, interval_ms)
        relative_bps = compute_relative_bps(price, candle_open)
        _validate_open_and_bps(candle_open, relative_bps, price)

        enriched = table.append_column(
            "candle_start_ms", pa.array(candle_start_ms, type=pa.int64())
        )
        enriched = enriched.append_column(
            "candle_end_ms", pa.array(candle_start_ms + interval_ms, type=pa.int64())
        )
        enriched = enriched.append_column("candle_open", pa.array(candle_open, type=pa.float64()))
        enriched = enriched.append_column("relative_bps", pa.array(relative_bps, type=pa.float64()))
        yield enriched.combine_chunks().to_batches()[0]


def build_enriched_trades(canonical_table: pa.Table, candles_table: pa.Table,
                           interval_ms: int = DEFAULT_INTERVAL_MS) -> pa.Table:
    """Small-data convenience wrapper over iter_enriched_batches for tests/CLI use."""
    batches = list(iter_enriched_batches([canonical_table], candles_table, interval_ms))
    if not batches:
        return canonical_table.append_column(
            "candle_start_ms", pa.array([], type=pa.int64())
        ).append_column(
            "candle_end_ms", pa.array([], type=pa.int64())
        ).append_column(
            "candle_open", pa.array([], type=pa.float64())
        ).append_column(
            "relative_bps", pa.array([], type=pa.float64())
        )
    return pa.Table.from_batches(batches)
