"""FootprintBuilder (systemplan.txt section 12): per-candle signed volume-profile footprints.

Streams enriched trades in bounded batches (the lesson from Milestone 2: a real month is
~100M+ rows, so no step here may materialize the full trade-level stream). The OUTPUT arrays
are tiny by construction - one row per candle in scope, 65 bins per channel - so the whole
per-candle accumulation lives comfortably in memory regardless of how many months are in a
fold's scope; only the per-batch trade-level arrays are transient.

Uses the same bucket-assignment logic as scalar overflow features (src.features.calibration),
so there is exactly one implementation of "which bucket does this trade fall in" - not one
formula for footprints and a different one for overflow scalars.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pyarrow as pa

from src.features.calibration import GridCalibration, assign_buckets


class FootprintInvariantError(RuntimeError):
    """systemplan.txt 12.2/28.4 invariants did not hold - indicates a bug in accumulation."""


@dataclass
class FootprintResult:
    candle_start_ms: np.ndarray          # [N] int64, aligned with volume_shape/delta_shape rows
    volume_shape: np.ndarray             # [N, K] float32
    delta_shape: np.ndarray              # [N, K] float32
    lower_overflow_fraction: np.ndarray  # [N] float64
    upper_overflow_fraction: np.ndarray  # [N] float64


def build_footprints_from_batches(
    enriched_batches: Iterable[pa.RecordBatch | pa.Table],
    candles_table: pa.Table,
    calibration: GridCalibration,
    interval_ms: int,
    epsilon: float = 1e-12,
    invariant_tolerance: float = 1e-6,
) -> FootprintResult:
    """candles_table must be the complete, gap-free grid covering every candle referenced by
    enriched_batches (one or more months, already concatenated + sorted) - the same contract
    enrichment.py's direct-index lookup depends on."""
    n = candles_table.num_rows
    k = calibration.number_of_bins
    grid_start = candles_table.column("candle_start_ms")[0].as_py()

    buy_grid = np.zeros((n, k), dtype=np.float64)
    sell_grid = np.zeros((n, k), dtype=np.float64)
    lower_overflow = np.zeros(n, dtype=np.float64)
    upper_overflow = np.zeros(n, dtype=np.float64)

    for record_batch in enriched_batches:
        table = record_batch if isinstance(record_batch, pa.Table) else pa.Table.from_batches([record_batch])
        if table.num_rows == 0:
            continue

        candle_start_ms = table.column("candle_start_ms").to_numpy(zero_copy_only=False)
        candle_index = (candle_start_ms - grid_start) // interval_ms
        if candle_index.min() < 0 or candle_index.max() >= n:
            raise ValueError(
                "enriched batch references a candle_start_ms outside candles_table's grid - "
                "candles_table must cover this batch's full time range"
            )

        relative_bps = table.column("relative_bps").to_numpy(zero_copy_only=False)
        quote_notional = table.column("quote_notional").to_numpy(zero_copy_only=False)
        aggressor_sign = table.column("aggressor_sign").to_numpy(zero_copy_only=False)
        bucket, is_lower_of, is_upper_of = assign_buckets(relative_bps, calibration, epsilon=1e-9)

        buy_mask = aggressor_sign > 0
        sell_mask = aggressor_sign < 0
        np.add.at(buy_grid, (candle_index[buy_mask], bucket[buy_mask]), quote_notional[buy_mask])
        np.add.at(sell_grid, (candle_index[sell_mask], bucket[sell_mask]), quote_notional[sell_mask])
        if is_lower_of.any():
            np.add.at(lower_overflow, candle_index[is_lower_of], quote_notional[is_lower_of])
        if is_upper_of.any():
            np.add.at(upper_overflow, candle_index[is_upper_of], quote_notional[is_upper_of])

    # Total candle quote comes from the already-validated candle table (Milestone 2), not by
    # re-summing buy_grid+sell_grid - this also gives us a natural cross-check invariant below.
    total_candle_quote = candles_table.column("quote_volume").to_numpy(zero_copy_only=False)
    total_candle_quote = np.nan_to_num(total_candle_quote, nan=0.0)
    denom = total_candle_quote[:, None] + epsilon

    total_quote_tk = buy_grid + sell_grid
    volume_shape = (total_quote_tk / denom).astype(np.float32)
    delta_shape = ((buy_grid - sell_grid) / denom).astype(np.float32)
    lower_overflow_fraction = lower_overflow / (total_candle_quote + epsilon)
    upper_overflow_fraction = upper_overflow / (total_candle_quote + epsilon)

    is_valid = candles_table.column("is_valid").to_numpy(zero_copy_only=False)
    _check_invariants(volume_shape, delta_shape, lower_overflow_fraction, upper_overflow_fraction,
                       is_valid, invariant_tolerance)

    return FootprintResult(
        candle_start_ms=candles_table.column("candle_start_ms").to_numpy(zero_copy_only=False).copy(),
        volume_shape=volume_shape,
        delta_shape=delta_shape,
        lower_overflow_fraction=lower_overflow_fraction,
        upper_overflow_fraction=upper_overflow_fraction,
    )


def _check_invariants(volume_shape: np.ndarray, delta_shape: np.ndarray,
                       lower_overflow_fraction: np.ndarray, upper_overflow_fraction: np.ndarray,
                       is_valid: np.ndarray, tol: float) -> None:
    if not is_valid.any():
        return
    v = volume_shape[is_valid]
    d = delta_shape[is_valid]
    lo = lower_overflow_fraction[is_valid]
    up = upper_overflow_fraction[is_valid]

    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(d)):
        raise FootprintInvariantError("non-finite value in volume_shape/delta_shape for a valid candle")
    if np.any(v < -tol):
        raise FootprintInvariantError("volume_shape has a negative value beyond tolerance")
    if np.any(np.abs(d) > v + tol):
        raise FootprintInvariantError("abs(delta_shape) > volume_shape + tolerance (systemplan.txt 12.2)")
    sums = v.sum(axis=1)
    if np.any(np.abs(sums - 1.0) > 1e-3):
        bad = int(np.argmax(np.abs(sums - 1.0) > 1e-3))
        raise FootprintInvariantError(
            f"sum(volume_shape) does not approximate 1 for a valid candle (row {bad}, sum={sums[bad]})"
        )
    if np.any(lo < -tol) or np.any(up < -tol):
        raise FootprintInvariantError("overflow fraction is negative beyond tolerance")
    if np.any(lo + up > 1.0 + 1e-3):
        raise FootprintInvariantError("lower_overflow_fraction + upper_overflow_fraction exceeds 1")
