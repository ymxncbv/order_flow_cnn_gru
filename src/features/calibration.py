"""FoldFeatureCalibrator (systemplan.txt section 11): price-grid range R, calibrated on the
fold's fit (training) window only, then applied unchanged to every other window in the fold.

Also holds the shared bin-assignment logic (11.3/11.4) used identically by FootprintBuilder
and the overflow-fraction scalar features, so there is exactly one implementation of "which
bucket does this trade fall in" for the whole pipeline (systemplan.txt section 5: no separate
formulas between components).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


class InsufficientCalibrationDataError(RuntimeError):
    """The fit window contains zero valid candles - R cannot be calibrated."""


@dataclass(frozen=True)
class GridCalibration:
    range_bps: float
    number_of_bins: int
    range_quantile: float
    range_rounding_bps: float
    fit_start_ms: int
    fit_end_ms: int
    candle_count_used: int


def compute_candle_excursions(candles_table: pa.Table) -> pa.Table:
    """systemplan.txt 11.1, evaluated only over valid candles.

    upper_excursion_bps = 10000 * ln(high/open)
    lower_excursion_bps = 10000 * ln(open/low)
    max_abs_excursion_bps = max(upper, lower)
    """
    valid = candles_table.filter(candles_table.column("is_valid"))
    upper = pc.multiply(10000.0, pc.ln(pc.divide(valid.column("high"), valid.column("open"))))
    lower = pc.multiply(10000.0, pc.ln(pc.divide(valid.column("open"), valid.column("low"))))
    max_abs = pc.max_element_wise(upper, lower)
    return pa.table({
        "candle_start_ms": valid.column("candle_start_ms"),
        "upper_excursion_bps": upper,
        "lower_excursion_bps": lower,
        "max_abs_excursion_bps": max_abs,
    })


def calibrate_grid_range(
    candles_table: pa.Table,
    fit_start_ms: int,
    fit_end_ms: int,
    *,
    range_quantile: float = 0.995,
    range_rounding_bps: float = 1.0,
    number_of_bins: int = 65,
) -> GridCalibration:
    """Fits R on valid candles within [fit_start_ms, fit_end_ms) only (systemplan.txt 11.2).
    Must never be called with validation/test/holdout data in scope."""
    mask = pc.and_(
        pc.greater_equal(candles_table.column("candle_start_ms"), fit_start_ms),
        pc.less(candles_table.column("candle_start_ms"), fit_end_ms),
    )
    fit_candles = candles_table.filter(mask)
    excursions = compute_candle_excursions(fit_candles)
    if excursions.num_rows == 0:
        raise InsufficientCalibrationDataError(
            f"no valid candles in fit window [{fit_start_ms}, {fit_end_ms}) - cannot calibrate R"
        )

    max_abs = excursions.column("max_abs_excursion_bps").to_numpy(zero_copy_only=False)
    r_raw = float(np.quantile(max_abs, range_quantile))
    r = np.ceil(r_raw / range_rounding_bps) * range_rounding_bps

    return GridCalibration(
        range_bps=float(r),
        number_of_bins=number_of_bins,
        range_quantile=range_quantile,
        range_rounding_bps=range_rounding_bps,
        fit_start_ms=fit_start_ms,
        fit_end_ms=fit_end_ms,
        candle_count_used=excursions.num_rows,
    )


def assign_buckets(relative_bps: np.ndarray, calibration: GridCalibration,
                    epsilon: float = 1e-9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """systemplan.txt 11.4. Returns (bucket_index, is_lower_overflow, is_upper_overflow).
    Shared by FootprintBuilder and the overflow-fraction scalar features - exactly one
    implementation of bucket assignment for the whole pipeline."""
    r = calibration.range_bps
    k = calibration.number_of_bins
    is_lower_overflow = relative_bps < -r
    is_upper_overflow = relative_bps > r
    clipped = np.clip(relative_bps, -r, r - epsilon)
    bucket = np.floor(((clipped + r) / (2 * r)) * k).astype(np.int64)
    bucket = np.clip(bucket, 0, k - 1)  # enforce 0 <= bucket < K per spec, guards fp edge cases
    return bucket, is_lower_overflow, is_upper_overflow
