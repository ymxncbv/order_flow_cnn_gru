"""Cross-consistency for the shared warm-up definition (Milestone 4 review, blocking fix 2):
ScalarFeatureBuilder and PurgedFoldBuilder must agree candle-for-candle, and the boundary
candle behaves per the frozen definition (strictly-prior valid count >= minimum)."""
import numpy as np
import pyarrow as pa

from src.features.history_state import causal_history_state
from src.features.scalars import ScalarFeatureConfig, build_scalar_features

MONTH_START = 1622505600000
INTERVAL_MS = 300_000


def test_boundary_semantics():
    is_valid = np.array([True] * 20)
    warmup, run = causal_history_state(is_valid, 10)
    # candle 9 has 9 valid strictly before it -> incomplete; candle 10 has 10 -> complete
    assert not warmup[9]
    assert warmup[10]
    assert run[19] == 20


def test_invalid_candles_reset_run_but_not_prior_count():
    is_valid = np.array([True] * 5 + [False] + [True] * 5)
    warmup, run = causal_history_state(is_valid, 3)
    assert not warmup[5]           # invalid candle is never warm-up complete
    assert warmup[6]               # 5 valid strictly before >= 3
    assert run[6] == 1             # run restarted after the gap
    assert run[4] == 5


def test_scalars_and_shared_helper_agree_exactly():
    n = 40
    rng = np.random.default_rng(7)
    is_valid_list = [bool(v) for v in rng.random(n) > 0.2]
    prices = 100.0 + np.cumsum(rng.normal(0, 0.3, n))
    table = pa.table({
        "candle_start_ms": pa.array([MONTH_START + k * INTERVAL_MS for k in range(n)], type=pa.int64()),
        "open": pa.array(prices, type=pa.float64()),
        "high": pa.array(prices + 0.5, type=pa.float64()),
        "low": pa.array(prices - 0.5, type=pa.float64()),
        "close": pa.array(prices, type=pa.float64()),
        "quote_volume": pa.array([1000.0] * n, type=pa.float64()),
        "delta_quote": pa.array([10.0] * n, type=pa.float64()),
        "aggregate_record_count": pa.array([50] * n, type=pa.int64()),
        "vwap": pa.array(prices, type=pa.float64()),
        "is_valid": pa.array(is_valid_list, type=pa.bool_()),
    })
    config = ScalarFeatureConfig(volume_half_life=64.0, record_count_half_life=64.0,
                                  volatility_short_half_life=16.0, volatility_long_half_life=64.0,
                                  sigma_floor=1e-7, minimum_warmup_candles=7)
    scalars = build_scalar_features(table, np.zeros(n), np.zeros(n), config)
    scalars_warmup = scalars.column("warmup_complete").to_pylist()

    helper_warmup, _ = causal_history_state(np.array(is_valid_list), 7)
    assert scalars_warmup == helper_warmup.tolist()
