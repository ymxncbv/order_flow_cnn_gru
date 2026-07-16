import numpy as np
import pyarrow as pa
import pytest

from src.features.scaling import (
    InsufficientScalingDataError,
    apply_scalar_scaler,
    fit_scalar_scaler,
)

MONTH_START = 1622505600000
INTERVAL_MS = 300_000


def _scalar_table(values: list[float], fit_end_idx: int | None = None) -> pa.Table:
    n = len(values)
    candle_start_ms = [MONTH_START + i * INTERVAL_MS for i in range(n)]
    return pa.table({
        "candle_start_ms": pa.array(candle_start_ms, type=pa.int64()),
        "is_valid": pa.array([True] * n, type=pa.bool_()),
        "warmup_complete": pa.array([True] * n, type=pa.bool_()),
        "feat_a": pa.array(values, type=pa.float64()),
    })


def test_fit_and_apply_scaler_basic():
    values = list(range(1, 101))  # 1..100
    table = _scalar_table([float(v) for v in values])
    fit_end = MONTH_START + 100 * INTERVAL_MS
    params = fit_scalar_scaler(table, ["feat_a"], MONTH_START, fit_end)
    assert params.center["feat_a"] == pytest.approx(50.5)
    scaled_table = apply_scalar_scaler(table, params)
    scaled = scaled_table.column("feat_a_scaled").to_numpy(zero_copy_only=False)
    # median-centered: element at value 50.5 (interpolated) should be ~0
    assert abs(scaled[49] + scaled[50]) < 1.0  # symmetric around center roughly


def test_clipping_applied():
    values = [0.0] * 98 + [-1000.0, 1000.0]  # two extreme outliers
    table = _scalar_table(values)
    fit_end = MONTH_START + 100 * INTERVAL_MS
    params = fit_scalar_scaler(table, ["feat_a"], MONTH_START, fit_end, clip_min=-8.0, clip_max=8.0)
    scaled_table = apply_scalar_scaler(table, params)
    scaled = scaled_table.column("feat_a_scaled").to_numpy(zero_copy_only=False)
    assert scaled.min() >= -8.0
    assert scaled.max() <= 8.0
    assert scaled[-1] == pytest.approx(8.0)
    assert scaled[-2] == pytest.approx(-8.0)


def test_scale_floor_prevents_division_by_near_zero():
    values = [1.0] * 100  # zero IQR
    table = _scalar_table(values)
    fit_end = MONTH_START + 100 * INTERVAL_MS
    params = fit_scalar_scaler(table, ["feat_a"], MONTH_START, fit_end, scale_floor=1e-3)
    assert params.scale["feat_a"] == pytest.approx(1e-3)


def test_insufficient_data_raises():
    table = _scalar_table([1.0])
    with pytest.raises(InsufficientScalingDataError):
        fit_scalar_scaler(table, ["feat_a"], MONTH_START, MONTH_START + INTERVAL_MS)


def test_scaler_only_uses_fit_window():
    # 50 calm values in-window, then a huge outlier just outside the fit window.
    values = [1.0] * 50 + [100000.0]
    table = _scalar_table(values)
    fit_end = MONTH_START + 50 * INTERVAL_MS
    params = fit_scalar_scaler(table, ["feat_a"], MONTH_START, fit_end)
    assert params.center["feat_a"] == pytest.approx(1.0)
    assert params.iqr["feat_a"] == pytest.approx(0.0)  # outlier excluded from IQR calc


def test_excludes_invalid_and_not_warmed_up_rows():
    n = 20
    candle_start_ms = [MONTH_START + i * INTERVAL_MS for i in range(n)]
    # indices 0-4: not warmed up (excluded); 5-14: valid+warmed-up (included); 15-19: invalid (excluded)
    is_valid = [True] * 15 + [False] * 5
    warmup = [False] * 5 + [True] * 15
    values = [9999.0] * 5 + [1.0] * 10 + [9999.0] * 5
    table = pa.table({
        "candle_start_ms": pa.array(candle_start_ms, type=pa.int64()),
        "is_valid": pa.array(is_valid, type=pa.bool_()),
        "warmup_complete": pa.array(warmup, type=pa.bool_()),
        "feat_a": pa.array(values, type=pa.float64()),
    })
    fit_end = MONTH_START + n * INTERVAL_MS
    params = fit_scalar_scaler(table, ["feat_a"], MONTH_START, fit_end)
    assert params.center["feat_a"] == pytest.approx(1.0)
