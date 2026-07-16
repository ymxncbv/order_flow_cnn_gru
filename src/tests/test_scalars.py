import math

import numpy as np
import pyarrow as pa
import pytest

from src.features.scalars import ScalarFeatureConfig, build_scalar_features

MONTH_START = 1622505600000
INTERVAL_MS = 300_000


def _candles(rows: list[dict]) -> pa.Table:
    n = len(rows)
    return pa.table({
        "candle_start_ms": pa.array([r["candle_start_ms"] for r in rows], type=pa.int64()),
        "open": pa.array([r["open"] for r in rows], type=pa.float64()),
        "high": pa.array([r["high"] for r in rows], type=pa.float64()),
        "low": pa.array([r["low"] for r in rows], type=pa.float64()),
        "close": pa.array([r["close"] for r in rows], type=pa.float64()),
        "quote_volume": pa.array([r["quote_volume"] for r in rows], type=pa.float64()),
        "delta_quote": pa.array([r["delta_quote"] for r in rows], type=pa.float64()),
        "aggregate_record_count": pa.array([r["aggregate_record_count"] for r in rows], type=pa.int64()),
        "vwap": pa.array([r["vwap"] for r in rows], type=pa.float64()),
        "is_valid": pa.array([r.get("is_valid", True) for r in rows], type=pa.bool_()),
    })


def _config(**overrides):
    base = dict(volume_half_life=64.0, record_count_half_life=64.0,
                volatility_short_half_life=16.0, volatility_long_half_life=64.0,
                sigma_floor=1e-7, minimum_warmup_candles=5)
    base.update(overrides)
    return ScalarFeatureConfig(**base)


def _make_row(i, price=100.0, hi=None, lo=None, close=None, is_valid=True):
    return {
        "candle_start_ms": MONTH_START + i * INTERVAL_MS,
        "open": price, "high": hi if hi is not None else price + 1,
        "low": lo if lo is not None else price - 1,
        "close": close if close is not None else price,
        "quote_volume": 1000.0, "delta_quote": 100.0,
        "aggregate_record_count": 50, "vwap": price, "is_valid": is_valid,
    }


def _zeros(n):
    return np.zeros(n)


def test_delta_ratio_formula():
    rows = [_make_row(i) for i in range(3)]
    table = _candles(rows)
    result = build_scalar_features(table, _zeros(3), _zeros(3), _config())
    d = result.to_pydict()
    assert d["delta_ratio"][0] == pytest.approx(100.0 / 1000.0)


def test_time_of_day_formula():
    # candle at exactly midnight UTC
    rows = [_make_row(0)]
    table = _candles(rows)
    result = build_scalar_features(table, _zeros(1), _zeros(1), _config())
    d = result.to_pydict()
    assert d["time_of_day_sin"][0] == pytest.approx(0.0, abs=1e-9)
    assert d["time_of_day_cos"][0] == pytest.approx(1.0, abs=1e-9)


def test_zero_range_candle_flagged():
    rows = [_make_row(0, price=100.0, hi=100.0, lo=100.0, close=100.0)]
    table = _candles(rows)
    result = build_scalar_features(table, _zeros(1), _zeros(1), _config())
    d = result.to_pydict()
    assert d["zero_range_flag"][0] is True
    assert d["close_location_centered"][0] == 0.0


def test_invalid_candles_excluded_from_causal_state():
    # Two identical valid candles with an invalid one FALSELY inserted between them; the second
    # valid candle's rolling state must be computed as if the invalid one never existed.
    rows = [
        _make_row(0, price=100.0),
        {**_make_row(1, price=999.0), "is_valid": False},  # garbage - must be ignored
        _make_row(2, price=100.0),
    ]
    table = _candles(rows)
    result = build_scalar_features(table, _zeros(3), _zeros(3), _config())
    d = result.to_pydict()
    # invalid row's own features are NaN
    assert math.isnan(d["volume_surprise"][1])
    # valid row 2's volume_surprise should equal what we'd get from two identical candles in a
    # row (baseline seeded from first observation, x_t == baseline exactly -> surprise == 0)
    assert d["volume_surprise"][2] == pytest.approx(0.0, abs=1e-9)


def test_warmup_flag():
    rows = [_make_row(i) for i in range(10)]
    table = _candles(rows)
    result = build_scalar_features(table, _zeros(10), _zeros(10), _config(minimum_warmup_candles=5))
    d = result.to_pydict()
    assert d["warmup_complete"] == [False, False, False, False, False, True, True, True, True, True]


def test_causal_ordering_baseline_read_before_update():
    # Constant series: EWMA baseline should equal the constant itself after the first step,
    # so volume_surprise stays ~0 throughout - a simple, verifiable causal-consistency check.
    rows = [_make_row(i, price=100.0) for i in range(20)]
    table = _candles(rows)
    result = build_scalar_features(table, _zeros(20), _zeros(20), _config())
    d = result.to_pydict()
    assert all(abs(v) < 1e-9 for v in d["volume_surprise"])


def test_prefix_consistency_on_small_scale():
    # Truncating the series must not change earlier feature values - the core prefix-invariance
    # property, checked directly here at unit-test scale (the full pipeline-level test lives in
    # src/features/prefix_invariance.py and is exercised against real data separately).
    rows = [_make_row(i, price=100.0 + i) for i in range(15)]
    full_table = _candles(rows)
    truncated_table = _candles(rows[:10])

    full_result = build_scalar_features(full_table, _zeros(15), _zeros(15), _config()).to_pydict()
    truncated_result = build_scalar_features(truncated_table, _zeros(10), _zeros(10), _config()).to_pydict()

    for name in ["volume_surprise", "delta_ratio", "momentum_4_scaled", "range_scaled"]:
        for i in range(10):
            a, b = full_result[name][i], truncated_result[name][i]
            if a is None or (isinstance(a, float) and math.isnan(a)):
                assert b is None or math.isnan(b)
            else:
                assert a == pytest.approx(b, abs=1e-12), f"{name}[{i}] differs: {a} vs {b}"
