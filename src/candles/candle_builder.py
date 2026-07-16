"""CandleBuilder + DataQualityValidator (systemplan.txt sections 9, 28.3).

Deterministic 5-minute OHLC candle construction via a single-pass streaming accumulator over
canonical trade batches (bounded memory: the accumulator holds at most one in-progress candle
plus the small, ~8640-row/month set of finalized candles - never the full trade-level data).

A complete UTC candle index is always produced (section 9.5: a genuinely missing candle is not
the same condition as a candle with zero trades in covered history, and neither is the same as
a candle before history coverage even begins - these get distinct invalid_reason values).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from src.candles.canonical import CanonicalStats
from src.candles.coverage import HistoryCoverage, PartitionCoverageError

DEFAULT_INTERVAL_MS = 300_000

# Scale-appropriate tolerances (Milestone 2 review): these check fundamentally different
# things and must not share one blanket epsilon.
PRICE_BOUND_RELATIVE_TOL = 1e-9   # low<=open<=high etc: individual observed floats, no accumulation
VWAP_RELATIVE_TOL = 1e-9          # vwap must fall within [low, high] mathematically
QUOTE_SUM_RELATIVE_TOL = 1e-9     # buy_quote+sell_quote partitions quote_volume exactly in theory
QUOTE_SUM_ABSOLUTE_TOL = 1e-6     # USDT-scale absolute floor for near-zero candles


class CandleInvariantError(RuntimeError):
    """A candle-level invariant that should hold by construction did not (systemplan.txt 28.3).
    This indicates a bug in aggregation, not a normal data condition - it is always fatal."""


class EmptyPartitionError(RuntimeError):
    """The canonical trade stream for this symbol/month contained zero rows. Distinct from a
    partition with data where some candles happen to have no trades."""


@dataclass
class CandleBuildReport:
    input_row_count: int
    canonical_row_count: int
    exact_duplicates_collapsed: int
    conflicting_duplicate_count: int
    total_candle_slots: int
    valid_candle_count: int
    invalid_candle_count: int
    invalid_reason_counts: dict[str, int]
    invariant_violations: list[str]


@dataclass
class OpenCandle:
    """One in-progress (or just-finalized) candle's accumulator state. Public (not
    module-private) because Milestone 9's live candle accumulator (src.live.live_candle_builder)
    holds one of these and folds in new trades via merge_candle_stats below - the exact same
    reducer the offline batch path uses, so live and offline candle construction can never
    formula-drift apart (systemplan.txt section 5's parity rule)."""
    candle_start_ms: int
    open: float
    high: float
    low: float
    close: float
    base_volume: float
    quote_volume: float
    buy_quote: float
    sell_quote: float
    count: int


def _group_stats(price: np.ndarray, quantity: np.ndarray, quote_notional: np.ndarray,
                  aggressor_sign: np.ndarray, start: int, end: int) -> dict:
    p = price[start:end]
    q = quantity[start:end]
    qn = quote_notional[start:end]
    sign = aggressor_sign[start:end]
    return {
        "open": float(p[0]), "close": float(p[-1]),
        "high": float(p.max()), "low": float(p.min()),
        "base_volume": float(q.sum()), "quote_volume": float(qn.sum()),
        "buy_quote": float(qn[sign > 0].sum()), "sell_quote": float(qn[sign < 0].sum()),
        "count": end - start,
    }


def merge_candle_stats(acc: OpenCandle, new: dict) -> OpenCandle:
    """Folds a new group's stats dict (shape: open/close/high/low/base_volume/quote_volume/
    buy_quote/sell_quote/count - see _group_stats) into an in-progress OpenCandle. `new` can
    describe a group of any size, including exactly one trade (src.live.live_candle_builder
    builds a size-1 stats dict per live trade and calls this same function) - the reducer itself
    has no batch-specific assumption baked in, which is what makes it safe to share verbatim."""
    return OpenCandle(
        candle_start_ms=acc.candle_start_ms,
        open=acc.open,
        close=new["close"],
        high=max(acc.high, new["high"]),
        low=min(acc.low, new["low"]),
        base_volume=acc.base_volume + new["base_volume"],
        quote_volume=acc.quote_volume + new["quote_volume"],
        buy_quote=acc.buy_quote + new["buy_quote"],
        sell_quote=acc.sell_quote + new["sell_quote"],
        count=acc.count + new["count"],
    )


def _accumulate_candles(
    canonical_batches: Iterable[pa.RecordBatch | pa.Table],
    interval_ms: int,
    month_start_ms: int,
    month_end_ms: int,
) -> tuple[list[OpenCandle], int]:
    """Single pass, O(1) memory beyond one in-progress candle. Returns (finalized_candles,
    total_row_count). Raises PartitionCoverageError if any row falls outside [month_start_ms,
    month_end_ms) - a wrong-partition or mixed-month input must fail loudly, never silently
    disappear via a later join."""
    finalized: list[OpenCandle] = []
    held: OpenCandle | None = None
    total_rows = 0

    for record_batch in canonical_batches:
        table = record_batch if isinstance(record_batch, pa.Table) else pa.Table.from_batches([record_batch])
        n = table.num_rows
        if n == 0:
            continue
        total_rows += n

        ts = table.column("transact_time_ms").to_numpy(zero_copy_only=False)
        if ts.min() < month_start_ms or ts.max() >= month_end_ms:
            raise PartitionCoverageError(
                f"canonical batch contains timestamps outside the requested month range "
                f"[{month_start_ms}, {month_end_ms}): min={ts.min()}, max={ts.max()}. "
                "A wrong or mixed-month partition must fail, not silently drop rows."
            )

        price = table.column("price").to_numpy(zero_copy_only=False)
        quantity = table.column("quantity").to_numpy(zero_copy_only=False)
        quote_notional = table.column("quote_notional").to_numpy(zero_copy_only=False)
        aggressor_sign = table.column("aggressor_sign").to_numpy(zero_copy_only=False)
        candle_start = (ts // interval_ms) * interval_ms

        boundary = np.empty(n, dtype=bool)
        boundary[0] = True
        boundary[1:] = candle_start[1:] != candle_start[:-1]
        group_start_indices = np.flatnonzero(boundary)
        group_bounds = list(group_start_indices) + [n]

        num_groups = len(group_start_indices)
        for gi in range(num_groups):
            start, end = group_bounds[gi], group_bounds[gi + 1]
            this_candle_start = int(candle_start[start])
            stats = _group_stats(price, quantity, quote_notional, aggressor_sign, start, end)
            is_first_group = (gi == 0)
            is_last_group = (gi == num_groups - 1)

            if is_first_group and held is not None and held.candle_start_ms == this_candle_start:
                current = merge_candle_stats(held, stats)
            else:
                if held is not None:
                    finalized.append(held)
                current = OpenCandle(candle_start_ms=this_candle_start, **stats)

            if is_last_group:
                held = current
            else:
                finalized.append(current)
                held = None

    if held is not None:
        finalized.append(held)
    return finalized, total_rows


def _month_start_ms(year: int, month: int) -> int:
    import datetime as dt
    return int(dt.datetime(year, month, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)


def _classify_slot(candle_start_ms: int, has_data: bool, coverage: HistoryCoverage,
                    interval_ms: int) -> tuple[bool, str | None]:
    coverage_candle_start = (coverage.start_ms // interval_ms) * interval_ms
    if candle_start_ms < coverage_candle_start:
        return False, "before_available_history"
    if candle_start_ms == coverage_candle_start and coverage.start_ms != coverage_candle_start:
        return False, "incomplete_history_start"
    if coverage.end_ms_exclusive is not None:
        coverage_end_candle_start = ((coverage.end_ms_exclusive - 1) // interval_ms) * interval_ms
        if candle_start_ms > coverage_end_candle_start:
            return False, "after_available_history"
        if (candle_start_ms == coverage_end_candle_start
                and coverage.end_ms_exclusive != coverage_end_candle_start + interval_ms):
            return False, "incomplete_history_end"
    if not has_data:
        return False, "no_trades_within_coverage"
    return True, None


def build_candles_from_batches(
    canonical_batches: Iterable[pa.RecordBatch | pa.Table],
    symbol: str,
    year: int,
    month: int,
    coverage: HistoryCoverage,
    interval_ms: int = DEFAULT_INTERVAL_MS,
    canonical_stats: "CanonicalStats | None" = None,
) -> tuple[pa.Table, CandleBuildReport]:
    """canonical_stats, if provided, should be the same CanonicalStats instance passed to
    iter_canonical_batches() upstream - by the time this function finishes consuming the
    batches, it is fully populated with the real Bronze-level input/dedup counts, which the
    report below is built from directly (no caller-side mutation of the report afterward,
    per Milestone 2 review issue 5). If not provided (small-data test convenience path via
    build_candles()), the report's input/canonical counts fall back to the observed row count
    with zero dedup, which is correct for an already-canonical test table.

    Thin wrapper over build_candles_for_range: derives the exact calendar-month bounds this
    (offline, monthly-partitioned) path always uses, then delegates. Milestone 9's live warmup
    backfill (src.live.state_reconstruction) needs the identical grid-fill/invariant-check
    pipeline over an arbitrary (non-month-aligned) recent window, so that logic lives in
    build_candles_for_range instead of being hardcoded to month bounds here."""
    month_start_ms = _month_start_ms(year, month)
    month_end_ms = _month_start_ms(year + (month == 12), (month % 12) + 1)
    return build_candles_for_range(canonical_batches, symbol, month_start_ms, month_end_ms,
                                    coverage, interval_ms, canonical_stats)


def build_candles_for_range(
    canonical_batches: Iterable[pa.RecordBatch | pa.Table],
    symbol: str,
    range_start_ms: int,
    range_end_ms: int,
    coverage: HistoryCoverage,
    interval_ms: int = DEFAULT_INTERVAL_MS,
    canonical_stats: "CanonicalStats | None" = None,
) -> tuple[pa.Table, CandleBuildReport]:
    """The actual candle-grid construction pipeline (streaming accumulation -> grid fill ->
    is_valid classification -> invariant checks), parameterized by an explicit [range_start_ms,
    range_end_ms) instead of a calendar month. `range_start_ms`/`range_end_ms` must both be
    aligned to interval_ms."""
    month_start_ms = range_start_ms
    month_end_ms = range_end_ms

    finalized, total_rows = _accumulate_candles(
        canonical_batches, interval_ms, month_start_ms, month_end_ms
    )
    if total_rows == 0:
        raise EmptyPartitionError(
            f"canonical trade stream for {symbol} [{range_start_ms}, {range_end_ms}) contained "
            "zero rows"
        )

    n = len(finalized)
    computed = pa.table({
        "candle_start_ms": pa.array([c.candle_start_ms for c in finalized], type=pa.int64()),
        "open": pa.array([c.open for c in finalized], type=pa.float64()),
        "high": pa.array([c.high for c in finalized], type=pa.float64()),
        "low": pa.array([c.low for c in finalized], type=pa.float64()),
        "close": pa.array([c.close for c in finalized], type=pa.float64()),
        "base_volume": pa.array([c.base_volume for c in finalized], type=pa.float64()),
        "quote_volume": pa.array([c.quote_volume for c in finalized], type=pa.float64()),
        "aggressive_buy_quote": pa.array([c.buy_quote for c in finalized], type=pa.float64()),
        "aggressive_sell_quote": pa.array([c.sell_quote for c in finalized], type=pa.float64()),
        "aggregate_record_count": pa.array([c.count for c in finalized], type=pa.int64()),
        "has_data": pa.array([True] * n, type=pa.bool_()),
    }) if n else pa.table({
        "candle_start_ms": pa.array([], type=pa.int64()),
        "open": pa.array([], type=pa.float64()), "high": pa.array([], type=pa.float64()),
        "low": pa.array([], type=pa.float64()), "close": pa.array([], type=pa.float64()),
        "base_volume": pa.array([], type=pa.float64()), "quote_volume": pa.array([], type=pa.float64()),
        "aggressive_buy_quote": pa.array([], type=pa.float64()),
        "aggressive_sell_quote": pa.array([], type=pa.float64()),
        "aggregate_record_count": pa.array([], type=pa.int64()),
        "has_data": pa.array([], type=pa.bool_()),
    })
    computed = computed.append_column(
        "vwap",
        pc.if_else(
            pc.greater(computed.column("base_volume"), 0),
            pc.divide(computed.column("quote_volume"), computed.column("base_volume")),
            pa.scalar(0.0, type=pa.float64()),
        ),
    )
    computed = computed.append_column(
        "delta_quote",
        pc.subtract(computed.column("aggressive_buy_quote"), computed.column("aggressive_sell_quote")),
    )

    # This join is now cheap: both sides are small (at most ~total_candle_slots rows, e.g.
    # 8640/month) - the earlier, expensive whole-trade-table join has already been eliminated
    # by pre-aggregating in the streaming pass above.
    all_starts = np.arange(month_start_ms, month_end_ms, interval_ms, dtype=np.int64)
    index_table = pa.table({"candle_start_ms": pa.array(all_starts, type=pa.int64())})
    full = index_table.join(computed, keys="candle_start_ms", join_type="left outer")
    full = full.sort_by([("candle_start_ms", "ascending")])
    has_data = pc.fill_null(full.column("has_data"), False)

    candle_starts_list = full.column("candle_start_ms").to_pylist()
    has_data_list = has_data.to_pylist()
    is_valid_list = []
    invalid_reason_list = []
    for cs, hd in zip(candle_starts_list, has_data_list):
        valid, reason = _classify_slot(cs, hd, coverage, interval_ms)
        is_valid_list.append(valid)
        invalid_reason_list.append(reason)

    full = full.append_column("candle_end_ms", pc.add(full.column("candle_start_ms"), interval_ms))
    full = full.append_column("is_valid", pa.array(is_valid_list, type=pa.bool_()))
    full = full.append_column("invalid_reason", pa.array(invalid_reason_list, type=pa.string()))
    full = full.append_column("symbol", pa.array([symbol] * full.num_rows, type=pa.string()))
    full = full.drop_columns(["has_data"])

    violations = _check_invariants(full)
    if violations:
        raise CandleInvariantError("; ".join(violations))

    invalid_reason_counts: dict[str, int] = {}
    for reason in invalid_reason_list:
        if reason is not None:
            invalid_reason_counts[reason] = invalid_reason_counts.get(reason, 0) + 1
    valid_count = sum(is_valid_list)

    if canonical_stats is not None:
        input_row_count = canonical_stats.input_row_count
        exact_duplicates_collapsed = canonical_stats.exact_duplicates_collapsed
        conflicting_duplicate_count = canonical_stats.conflicting_duplicate_count
    else:
        input_row_count = total_rows
        exact_duplicates_collapsed = 0
        conflicting_duplicate_count = 0

    report = CandleBuildReport(
        input_row_count=input_row_count,
        canonical_row_count=total_rows,
        exact_duplicates_collapsed=exact_duplicates_collapsed,
        conflicting_duplicate_count=conflicting_duplicate_count,
        total_candle_slots=full.num_rows,
        valid_candle_count=valid_count,
        invalid_candle_count=full.num_rows - valid_count,
        invalid_reason_counts=invalid_reason_counts,
        invariant_violations=violations,
    )
    return full, report


def build_candles(canonical_table: pa.Table, symbol: str, year: int, month: int,
                   coverage: HistoryCoverage, interval_ms: int = DEFAULT_INTERVAL_MS
                   ) -> tuple[pa.Table, CandleBuildReport]:
    """Small-data convenience wrapper over build_candles_from_batches for tests/CLI use -
    accepts one in-memory table instead of a batch iterator."""
    return build_candles_from_batches([canonical_table], symbol, year, month, coverage, interval_ms)


def _check_invariants(candles: pa.Table) -> list[str]:
    """systemplan.txt 28.3, evaluated only over valid (has-data, in-coverage) candles - these
    should hold by construction; any failure indicates a bug in aggregation above, not a data
    condition. Null-safe: pc.all() silently ignores nulls in Arrow, so every boolean check here
    explicitly fills null with False first (a null result must count as a failure, not be
    skipped)."""
    valid_mask = candles.column("is_valid")
    valid = candles.filter(valid_mask)
    if valid.num_rows == 0:
        return []

    violations = []

    def _check(name: str, ok_array: pa.Array) -> None:
        safe_ok = pc.fill_null(ok_array, False)
        if not pc.all(safe_ok).as_py():
            bad_count = valid.num_rows - (pc.sum(pc.cast(safe_ok, pa.int64())).as_py() or 0)
            violations.append(f"{name}: {bad_count} candle(s) violate this invariant")

    def _finite(col: pa.Array) -> pa.Array:
        return pc.and_(pc.is_valid(col), pc.and_(pc.not_equal(col, float("inf")),
                                                  pc.not_equal(col, float("-inf"))))

    numeric_fields = ["open", "high", "low", "close", "base_volume", "quote_volume",
                       "aggressive_buy_quote", "aggressive_sell_quote", "delta_quote", "vwap"]
    for f in numeric_fields:
        _check(f"{f} is non-null and finite", _finite(valid.column(f)))
    _check("aggregate_record_count is non-null", pc.is_valid(valid.column("aggregate_record_count")))

    rel = PRICE_BOUND_RELATIVE_TOL
    _check("low <= open", pc.less_equal(valid.column("low"), pc.add(valid.column("open"), rel)))
    _check("open <= high", pc.less_equal(valid.column("open"), pc.add(valid.column("high"), rel)))
    _check("low <= close", pc.less_equal(valid.column("low"), pc.add(valid.column("close"), rel)))
    _check("close <= high", pc.less_equal(valid.column("close"), pc.add(valid.column("high"), rel)))
    _check("high >= low", pc.greater_equal(valid.column("high"), valid.column("low")))
    _check("quote_volume > 0", pc.greater(valid.column("quote_volume"), 0))
    _check("base_volume > 0", pc.greater(valid.column("base_volume"), 0))
    _check("aggregate_record_count > 0", pc.greater(valid.column("aggregate_record_count"), 0))

    vwap_tol = VWAP_RELATIVE_TOL
    vwap_ok = pc.and_(
        pc.less_equal(valid.column("low"), pc.add(valid.column("vwap"),
                                                    pc.multiply(pc.abs(valid.column("vwap")), vwap_tol))),
        pc.greater_equal(valid.column("high"), pc.subtract(valid.column("vwap"),
                                                             pc.multiply(pc.abs(valid.column("vwap")), vwap_tol))),
    )
    _check("vwap between low and high", vwap_ok)

    sum_diff = pc.abs(pc.subtract(
        pc.add(valid.column("aggressive_buy_quote"), valid.column("aggressive_sell_quote")),
        valid.column("quote_volume"),
    ))
    sum_tolerance = pc.add(
        pc.multiply(pc.abs(valid.column("quote_volume")), QUOTE_SUM_RELATIVE_TOL),
        QUOTE_SUM_ABSOLUTE_TOL,
    )
    _check("buy_quote + sell_quote == quote_volume", pc.less_equal(sum_diff, sum_tolerance))

    delta_diff = pc.abs(pc.subtract(
        valid.column("delta_quote"),
        pc.subtract(valid.column("aggressive_buy_quote"), valid.column("aggressive_sell_quote")),
    ))
    _check("delta_quote == buy_quote - sell_quote", pc.less_equal(delta_diff, sum_tolerance))

    return violations
