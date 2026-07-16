from unittest import mock

import numpy as np
import pyarrow as pa
import pytest

from src.features.prefix_invariance import PrefixInvarianceError, check_scalar_prefix_invariance
from src.features.scalars import ScalarFeatureConfig

MONTH_START = 1622505600000
INTERVAL_MS = 300_000


def _candles(n: int) -> pa.Table:
    rng = np.random.default_rng(42)
    prices = 100.0 + np.cumsum(rng.normal(0, 0.5, n))
    return pa.table({
        "candle_start_ms": pa.array([MONTH_START + i * INTERVAL_MS for i in range(n)], type=pa.int64()),
        "open": pa.array(prices, type=pa.float64()),
        "high": pa.array(prices + rng.uniform(0.1, 1.0, n), type=pa.float64()),
        "low": pa.array(prices - rng.uniform(0.1, 1.0, n), type=pa.float64()),
        "close": pa.array(prices + rng.normal(0, 0.2, n), type=pa.float64()),
        "quote_volume": pa.array(rng.uniform(1000, 5000, n), type=pa.float64()),
        "delta_quote": pa.array(rng.normal(0, 500, n), type=pa.float64()),
        "aggregate_record_count": pa.array(rng.integers(10, 200, n), type=pa.int64()),
        "vwap": pa.array(prices, type=pa.float64()),
        "is_valid": pa.array([True] * n, type=pa.bool_()),
    })


def _config():
    return ScalarFeatureConfig(volume_half_life=64.0, record_count_half_life=64.0,
                                volatility_short_half_life=16.0, volatility_long_half_life=64.0,
                                sigma_floor=1e-7, minimum_warmup_candles=10)


def test_correct_implementation_passes():
    candles = _candles(200)
    zeros = np.zeros(200)
    report = check_scalar_prefix_invariance(candles, zeros, zeros, _config(), [50, 100, 150])
    assert report.passed
    assert report.failing_features == []


def test_catches_injected_lookahead_bug():
    candles = _candles(200)
    zeros = np.zeros(200)

    import src.features.scalars as scalars_mod
    original = scalars_mod.ewma_baseline_and_series

    def leaky_ewma(x, half_life):
        baseline, ewma = original(x, half_life)
        # Inject leakage: baseline at t now depends on the LAST value of the whole series,
        # which differs between the full run and any truncated run - must be caught.
        if len(x) > 0:
            baseline = baseline.copy()
            baseline[:-1] += 1e-3 * x[-1]
        return baseline, ewma

    with mock.patch.object(scalars_mod, "ewma_baseline_and_series", side_effect=leaky_ewma):
        with pytest.raises(PrefixInvarianceError):
            check_scalar_prefix_invariance(candles, zeros, zeros, _config(), [50, 100, 150])


def test_cutoff_out_of_range_raises_value_error():
    candles = _candles(10)
    zeros = np.zeros(10)
    with pytest.raises(ValueError):
        check_scalar_prefix_invariance(candles, zeros, zeros, _config(), [20])
