import math

import numpy as np
import pyarrow as pa
import pytest

from src.features.calibration import (
    InsufficientCalibrationDataError,
    assign_buckets,
    calibrate_grid_range,
    compute_candle_excursions,
)

MONTH_START = 1622505600000
INTERVAL_MS = 300_000


def _candles(rows: list[dict]) -> pa.Table:
    n = len(rows)
    return pa.table({
        "candle_start_ms": pa.array([r["candle_start_ms"] for r in rows], type=pa.int64()),
        "open": pa.array([r["open"] for r in rows], type=pa.float64()),
        "high": pa.array([r["high"] for r in rows], type=pa.float64()),
        "low": pa.array([r["low"] for r in rows], type=pa.float64()),
        "close": pa.array([r.get("close", r["open"]) for r in rows], type=pa.float64()),
        "is_valid": pa.array([r.get("is_valid", True) for r in rows], type=pa.bool_()),
    })


def test_excursion_formula():
    rows = [{"candle_start_ms": MONTH_START, "open": 100.0, "high": 101.0, "low": 99.0}]
    excursions = compute_candle_excursions(_candles(rows))
    d = excursions.to_pydict()
    assert d["upper_excursion_bps"][0] == pytest.approx(10000 * math.log(101.0 / 100.0))
    assert d["lower_excursion_bps"][0] == pytest.approx(10000 * math.log(100.0 / 99.0))
    assert d["max_abs_excursion_bps"][0] == max(d["upper_excursion_bps"][0], d["lower_excursion_bps"][0])


def test_invalid_candles_excluded_from_excursions():
    rows = [
        {"candle_start_ms": MONTH_START, "open": 100.0, "high": 101.0, "low": 99.0, "is_valid": True},
        {"candle_start_ms": MONTH_START + INTERVAL_MS, "open": 100.0, "high": 999.0, "low": 1.0, "is_valid": False},
    ]
    excursions = compute_candle_excursions(_candles(rows))
    assert excursions.num_rows == 1


def test_calibrate_grid_range_only_uses_fit_window():
    # 100 calm candles in the fit window, then one wild candle just outside it.
    rows = []
    for i in range(100):
        rows.append({"candle_start_ms": MONTH_START + i * INTERVAL_MS, "open": 100.0,
                      "high": 100.5, "low": 99.5})
    wild_start = MONTH_START + 100 * INTERVAL_MS
    rows.append({"candle_start_ms": wild_start, "open": 100.0, "high": 500.0, "low": 1.0})

    fit_end = wild_start  # excludes the wild candle
    calibration = calibrate_grid_range(_candles(rows), MONTH_START, fit_end,
                                        range_quantile=0.995, range_rounding_bps=1.0)
    assert calibration.range_bps < 100  # nowhere near the wild candle's huge excursion
    assert calibration.candle_count_used == 100


def test_calibrate_grid_range_empty_fit_window_raises():
    rows = [{"candle_start_ms": MONTH_START, "open": 100.0, "high": 101.0, "low": 99.0}]
    with pytest.raises(InsufficientCalibrationDataError):
        calibrate_grid_range(_candles(rows), MONTH_START + 10_000_000, MONTH_START + 20_000_000)


def test_bucket_assignment_center_is_zero():
    from src.features.calibration import GridCalibration
    calibration = GridCalibration(range_bps=10.0, number_of_bins=65, range_quantile=0.995,
                                   range_rounding_bps=1.0, fit_start_ms=0, fit_end_ms=1, candle_count_used=1)
    bucket, lower_of, upper_of = assign_buckets(np.array([0.0]), calibration)
    assert bucket[0] == 32  # exact center of 65 bins (0-indexed)
    assert not lower_of[0] and not upper_of[0]


def test_bucket_assignment_overflow_flags():
    from src.features.calibration import GridCalibration
    calibration = GridCalibration(range_bps=10.0, number_of_bins=65, range_quantile=0.995,
                                   range_rounding_bps=1.0, fit_start_ms=0, fit_end_ms=1, candle_count_used=1)
    bucket, lower_of, upper_of = assign_buckets(np.array([-20.0, 20.0]), calibration)
    assert lower_of[0] and not upper_of[0]
    assert upper_of[1] and not lower_of[1]
    # overflow values still get clipped into valid bucket range for spatial assignment
    assert 0 <= bucket[0] < 65
    assert 0 <= bucket[1] < 65
    assert bucket[0] == 0    # clipped to lowest bucket
    assert bucket[1] == 64   # clipped to highest bucket


def test_bucket_assignment_within_range():
    from src.features.calibration import GridCalibration
    calibration = GridCalibration(range_bps=10.0, number_of_bins=65, range_quantile=0.995,
                                   range_rounding_bps=1.0, fit_start_ms=0, fit_end_ms=1, candle_count_used=1)
    bucket, lower_of, upper_of = assign_buckets(np.array([5.0]), calibration)
    assert not lower_of[0] and not upper_of[0]
    assert 0 <= bucket[0] < 65
