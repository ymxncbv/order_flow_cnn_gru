import numpy as np
import pyarrow as pa
import pytest

from src.features.calibration import GridCalibration
from src.features.footprint import FootprintInvariantError, build_footprints_from_batches

MONTH_START = 1622505600000
INTERVAL_MS = 300_000


def _candles(rows: list[dict]) -> pa.Table:
    return pa.table({
        "candle_start_ms": pa.array([r["candle_start_ms"] for r in rows], type=pa.int64()),
        "quote_volume": pa.array([r["quote_volume"] for r in rows], type=pa.float64()),
        "is_valid": pa.array([r.get("is_valid", True) for r in rows], type=pa.bool_()),
    })


def _enriched(rows: list[dict]) -> pa.Table:
    return pa.table({
        "candle_start_ms": pa.array([r["candle_start_ms"] for r in rows], type=pa.int64()),
        "relative_bps": pa.array([r["relative_bps"] for r in rows], type=pa.float64()),
        "quote_notional": pa.array([r["quote_notional"] for r in rows], type=pa.float64()),
        "aggressor_sign": pa.array([r["aggressor_sign"] for r in rows], type=pa.int8()),
    })


def _calibration(range_bps=10.0, k=65):
    return GridCalibration(range_bps=range_bps, number_of_bins=k, range_quantile=0.995,
                            range_rounding_bps=1.0, fit_start_ms=0, fit_end_ms=1, candle_count_used=1)


def test_single_candle_two_trades_at_center():
    candles = _candles([{"candle_start_ms": MONTH_START, "quote_volume": 300.0}])
    enriched = _enriched([
        {"candle_start_ms": MONTH_START, "relative_bps": 0.0, "quote_notional": 200.0, "aggressor_sign": 1},
        {"candle_start_ms": MONTH_START, "relative_bps": 0.0, "quote_notional": 100.0, "aggressor_sign": -1},
    ])
    result = build_footprints_from_batches([enriched], candles, _calibration(), INTERVAL_MS)
    center = 32
    assert result.volume_shape[0, center] == pytest.approx(1.0, abs=1e-5)
    assert result.delta_shape[0, center] == pytest.approx((200.0 - 100.0) / 300.0, abs=1e-5)
    assert result.volume_shape[0].sum() == pytest.approx(1.0, abs=1e-5)


def test_overflow_fractions():
    candles = _candles([{"candle_start_ms": MONTH_START, "quote_volume": 100.0}])
    enriched = _enriched([
        {"candle_start_ms": MONTH_START, "relative_bps": -50.0, "quote_notional": 20.0, "aggressor_sign": 1},  # lower overflow
        {"candle_start_ms": MONTH_START, "relative_bps": 50.0, "quote_notional": 30.0, "aggressor_sign": -1},  # upper overflow
        {"candle_start_ms": MONTH_START, "relative_bps": 0.0, "quote_notional": 50.0, "aggressor_sign": 1},
    ])
    result = build_footprints_from_batches([enriched], candles, _calibration(range_bps=10.0), INTERVAL_MS)
    assert result.lower_overflow_fraction[0] == pytest.approx(0.20, abs=1e-5)
    assert result.upper_overflow_fraction[0] == pytest.approx(0.30, abs=1e-5)


def test_invalid_candle_not_checked_for_invariants():
    candles = _candles([{"candle_start_ms": MONTH_START, "quote_volume": 0.0, "is_valid": False}])
    enriched = _enriched([])
    result = build_footprints_from_batches([enriched], candles, _calibration(), INTERVAL_MS)
    assert result.volume_shape[0].sum() == pytest.approx(0.0)  # no data, no crash


def test_batches_split_across_multiple_chunks_accumulate_correctly():
    candles = _candles([{"candle_start_ms": MONTH_START, "quote_volume": 300.0}])
    batch1 = _enriched([
        {"candle_start_ms": MONTH_START, "relative_bps": 0.0, "quote_notional": 100.0, "aggressor_sign": 1},
    ])
    batch2 = _enriched([
        {"candle_start_ms": MONTH_START, "relative_bps": 0.0, "quote_notional": 100.0, "aggressor_sign": 1},
        {"candle_start_ms": MONTH_START, "relative_bps": 0.0, "quote_notional": 100.0, "aggressor_sign": -1},
    ])
    result = build_footprints_from_batches([batch1, batch2], candles, _calibration(), INTERVAL_MS)
    center = 32
    assert result.volume_shape[0, center] == pytest.approx(1.0, abs=1e-5)
    assert result.delta_shape[0, center] == pytest.approx((200.0 - 100.0) / 300.0, abs=1e-5)


def test_trade_outside_grid_raises():
    candles = _candles([{"candle_start_ms": MONTH_START, "quote_volume": 100.0}])
    far_future = _enriched([
        {"candle_start_ms": MONTH_START + 1000 * INTERVAL_MS, "relative_bps": 0.0,
         "quote_notional": 100.0, "aggressor_sign": 1},
    ])
    with pytest.raises(ValueError):
        build_footprints_from_batches([far_future], candles, _calibration(), INTERVAL_MS)


def test_delta_exceeding_volume_invariant_violation_detected():
    # Craft data where the reported quote_volume is deliberately too small relative to trades,
    # which would make volume_shape sum far from 1 - simulating a corrupted candle table.
    candles = _candles([{"candle_start_ms": MONTH_START, "quote_volume": 1.0}])  # way too small
    enriched = _enriched([
        {"candle_start_ms": MONTH_START, "relative_bps": 0.0, "quote_notional": 1000.0, "aggressor_sign": 1},
    ])
    with pytest.raises(FootprintInvariantError):
        build_footprints_from_batches([enriched], candles, _calibration(), INTERVAL_MS)
