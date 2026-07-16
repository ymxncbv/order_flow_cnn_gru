"""Milestone 9: unit-level offline/live parity check for the two lowest-level live modules
(src.live.live_candle_builder, src.live.rolling_feature_state) against the real offline batch
pipeline (src.candles.candle_builder, src.candles.enrichment, src.features.footprint,
src.features.scalars) on small synthetic trades. This is deliberately separate from (and runs
before, in dependency order) the full end-to-end offline/live parity test against real data -
if the low-level incremental primitives disagree with the batch functions even here, on a tiny
synthetic example, nothing built on top of them can be trusted.
"""
import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

from src.candles.aggressor import aggressor_sign_from_is_buyer_maker
from src.candles.candle_builder import DEFAULT_INTERVAL_MS, build_candles
from src.candles.coverage import HistoryCoverage
from src.candles.enrichment import build_enriched_trades
from src.features.calibration import GridCalibration
from src.features.footprint import build_footprints_from_batches
from src.features.scalars import SCALAR_FEATURE_NAMES, ScalarFeatureConfig, build_scalar_features
from src.features.scaling import ScalarScalerParams
from src.live.live_candle_builder import LiveCandleAccumulator, RawTrade
from src.live.rolling_feature_state import (
    LiveFeatureState,
    update_with_invalid_candle,
    update_with_valid_candle,
)

INTERVAL_MS = DEFAULT_INTERVAL_MS
TEST_YEAR, TEST_MONTH = 2023, 11
T0 = int(dt.datetime(TEST_YEAR, TEST_MONTH, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
N_CANDLES = 60

CALIBRATION = GridCalibration(range_bps=50.0, number_of_bins=9, range_quantile=0.995,
                               range_rounding_bps=1.0, fit_start_ms=T0, fit_end_ms=T0 + 1,
                               candle_count_used=1)
SCALAR_CONFIG = ScalarFeatureConfig(
    volume_half_life=8, record_count_half_life=8, volatility_short_half_life=4,
    volatility_long_half_life=16, sigma_floor=1e-7, minimum_warmup_candles=10,
)
SCALER_PARAMS = ScalarScalerParams(
    center={name: 0.0 for name in SCALAR_FEATURE_NAMES},
    scale={name: 1.0 for name in SCALAR_FEATURE_NAMES},
    iqr={name: 1.0 for name in SCALAR_FEATURE_NAMES},
    clip_min=-8.0, clip_max=8.0, scale_floor=1e-6,
    fit_start_ms=T0, fit_end_ms=T0 + 1, feature_names=tuple(SCALAR_FEATURE_NAMES),
)


def _generate_synthetic_trades(rng, n_candles=N_CANDLES, min_trades=20, max_trades=60):
    """Trades within each 5-minute candle, timestamps strictly increasing, a random walk price,
    occasionally a fully-empty candle to exercise the invalid/no-data path too."""
    rows = []
    agg_id = 0
    price = 30000.0
    for k in range(n_candles):
        candle_start = T0 + k * INTERVAL_MS
        if k in (7, 23):  # deliberately empty candles
            continue
        n_trades = rng.integers(min_trades, max_trades)
        offsets = np.sort(rng.integers(0, INTERVAL_MS, size=n_trades))
        for off in offsets:
            price *= float(np.exp(rng.normal(0, 0.0004)))
            qty = float(rng.uniform(0.001, 0.5))
            is_buyer_maker = bool(rng.random() < 0.5)
            rows.append({
                "agg_trade_id": agg_id, "price": price, "quantity": qty,
                "first_trade_id": agg_id * 2, "last_trade_id": agg_id * 2 + 1,
                "transact_time_ms": int(candle_start + off), "is_buyer_maker": is_buyer_maker,
            })
            agg_id += 1
    return rows


def _offline_pipeline(rows):
    n = len(rows)
    is_buyer_maker = pa.array([r["is_buyer_maker"] for r in rows], type=pa.bool_())
    price = pa.array([r["price"] for r in rows], type=pa.float64())
    quantity = pa.array([r["quantity"] for r in rows], type=pa.float64())
    canonical = pa.table({
        "agg_trade_id": pa.array([r["agg_trade_id"] for r in rows], type=pa.int64()),
        "price": price, "quantity": quantity,
        "first_trade_id": pa.array([r["first_trade_id"] for r in rows], type=pa.int64()),
        "last_trade_id": pa.array([r["last_trade_id"] for r in rows], type=pa.int64()),
        "transact_time_ms": pa.array([r["transact_time_ms"] for r in rows], type=pa.int64()),
        "is_buyer_maker": is_buyer_maker,
        "quote_notional": pa.array(np.asarray(price.to_numpy()) * np.asarray(quantity.to_numpy()),
                                    type=pa.float64()),
        "aggressor_sign": pa.array(
            [aggressor_sign_from_is_buyer_maker(r["is_buyer_maker"]) for r in rows], type=pa.int8()),
    })
    coverage = HistoryCoverage(start_ms=T0, end_ms_exclusive=T0 + N_CANDLES * INTERVAL_MS)
    candles, _ = build_candles(canonical, "TEST", 2023, 11, coverage, interval_ms=INTERVAL_MS)
    # build_candles infers year/month bounds from the (year, month) args, not from T0 - restrict
    # to exactly our synthetic grid for a clean, direct comparison instead of a whole month.
    enriched = build_enriched_trades(canonical, candles, interval_ms=INTERVAL_MS)
    footprints = build_footprints_from_batches([enriched], candles, CALIBRATION, INTERVAL_MS)
    scalars = build_scalar_features(candles, footprints.lower_overflow_fraction,
                                     footprints.upper_overflow_fraction, SCALAR_CONFIG)
    return candles, footprints, scalars


def _live_pipeline(rows):
    accumulator = LiveCandleAccumulator(CALIBRATION, next_expected_candle_start_ms=T0,
                                        interval_ms=INTERVAL_MS)
    state = LiveFeatureState(
        volume_ewma_prev=0.0, count_ewma_prev=0.0, return_sq_short_ewma_prev=0.0,
        return_sq_long_ewma_prev=0.0, prev_close=None,
    )
    # Seed exactly like _ewma_baseline_and_series does: prev = x[0] for each series. Since the
    # live path starts from a state object (normally reconstructed from real history, per
    # state_reconstruction.py), and the offline batch path seeds from the series' own first
    # element, seed the live state's very first baselines from the first valid candle found -
    # done inline below on the first valid candle, exactly mirroring the offline seed rule.
    seeded = False
    live_rows = []
    grace_ms = 0  # finalize exactly at the scheduled boundary for this deterministic test

    trade_iter = iter(rows)
    row = next(trade_iter, None)
    now_ms = T0
    end_ms = T0 + N_CANDLES * INTERVAL_MS + grace_ms
    while now_ms <= end_ms:
        while row is not None and row["transact_time_ms"] < now_ms:
            accumulator.ingest_trade(RawTrade(**row))
            row = next(trade_iter, None)
        for finalized in accumulator.maybe_finalize(now_ms, grace_ms):
            if not finalized.is_valid:
                state = update_with_invalid_candle(state)
                live_rows.append(None)
                continue
            if not seeded:
                # Match _ewma_baseline_and_series's x[0] seeding for the very first valid candle.
                state.volume_ewma_prev = finalized.candle.quote_volume
                state.count_ewma_prev = float(finalized.candle.count)
                seeded = True
            state, scalar_row, footprint_row = update_with_valid_candle(
                state, finalized.candle, finalized.buy_grid, finalized.sell_grid,
                finalized.lower_overflow, finalized.upper_overflow, SCALAR_CONFIG, SCALER_PARAMS,
                minimum_warmup_candles=SCALAR_CONFIG.minimum_warmup_candles,
            )
            live_rows.append((finalized, scalar_row, footprint_row))
        now_ms += INTERVAL_MS
    # Drain any trades that arrived exactly at/after the loop's last tick (shouldn't happen for
    # well-formed synthetic data covering exactly N_CANDLES candles, but fail loudly if so).
    assert row is None, "synthetic trade stream extends past the test's candle grid"
    return live_rows


def test_candle_ohlcv_matches_offline():
    rng = np.random.default_rng(0)
    rows = _generate_synthetic_trades(rng)
    candles, _, _ = _offline_pipeline(rows)
    live_rows = _live_pipeline(rows)

    assert len(live_rows) == N_CANDLES
    for k in range(N_CANDLES):
        offline_row = candles.slice(k, 1).to_pylist()[0]
        live = live_rows[k]
        if not offline_row["is_valid"]:
            assert live is None
            continue
        finalized, _, _ = live
        assert finalized.is_valid
        c = finalized.candle
        assert c.open == pytest.approx(offline_row["open"])
        assert c.high == pytest.approx(offline_row["high"])
        assert c.low == pytest.approx(offline_row["low"])
        assert c.close == pytest.approx(offline_row["close"])
        assert c.quote_volume == pytest.approx(offline_row["quote_volume"])
        assert c.buy_quote == pytest.approx(offline_row["aggressive_buy_quote"])
        assert c.sell_quote == pytest.approx(offline_row["aggressive_sell_quote"])
        assert c.count == offline_row["aggregate_record_count"]


def test_scalars_and_footprint_match_offline():
    rng = np.random.default_rng(1)
    rows = _generate_synthetic_trades(rng)
    candles, footprints, scalars = _offline_pipeline(rows)
    live_rows = _live_pipeline(rows)

    is_valid = candles.column("is_valid").to_pylist()
    for k in range(N_CANDLES):
        if not is_valid[k]:
            assert live_rows[k] is None
            continue
        finalized, scalar_row, (volume_shape, delta_shape) = live_rows[k]

        offline_scalars = scalars.slice(k, 1).to_pylist()[0]
        for name in SCALAR_FEATURE_NAMES:
            off_val = offline_scalars[name]
            live_val = scalar_row.raw[name]
            if np.isnan(off_val):
                assert np.isnan(live_val), f"{name} at candle {k}: offline nan, live {live_val}"
            else:
                # Relative, not absolute, tolerance: offline sums per-candle volumes via numpy's
                # pairwise .sum(), live accumulates the same quantities via sequential addition
                # one trade at a time - both implement the identical formula, but can accumulate
                # floating-point rounding error in a different order. Features that divide by a
                # near-sigma_floor denominator (e.g. vwap_offset_scaled on an early, low-history
                # candle) amplify that tiny relative difference into a larger-looking absolute
                # one, so only a relative comparison is meaningful here.
                assert live_val == pytest.approx(off_val, rel=1e-6, abs=1e-6), (
                    f"{name} at candle {k}: offline={off_val} live={live_val}")

        assert scalar_row.warmup_complete == offline_scalars["warmup_complete"]
        assert scalar_row.zero_range_flag == offline_scalars["zero_range_flag"]

        np.testing.assert_allclose(volume_shape, footprints.volume_shape[k], atol=1e-6)
        np.testing.assert_allclose(delta_shape, footprints.delta_shape[k], atol=1e-6)


def test_late_event_recorded_not_rewritten():
    accumulator = LiveCandleAccumulator(CALIBRATION, next_expected_candle_start_ms=T0,
                                         interval_ms=INTERVAL_MS)
    accumulator.ingest_trade(RawTrade(1, 100.0, 1.0, 1, 1, T0 + 1000, False))
    finalized = accumulator.maybe_finalize(T0 + INTERVAL_MS, 0)
    assert len(finalized) == 1 and finalized[0].is_valid
    original_close = finalized[0].candle.close

    # A trade timestamped for the NOW-finalized interval must not resurrect/rewrite it.
    accumulator.ingest_trade(RawTrade(2, 999.0, 1.0, 2, 2, T0 + 2000, False))
    assert accumulator.late_event_count == 1
    later = accumulator.maybe_finalize(T0 + 2 * INTERVAL_MS, 0)
    # The next interval is empty (no trades arrived within [T0+INTERVAL_MS, T0+2*INTERVAL_MS)) -
    # it must be reported invalid, not silently populated from the late trade.
    assert len(later) == 1 and not later[0].is_valid
    assert original_close == pytest.approx(100.0)
