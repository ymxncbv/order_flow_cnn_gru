"""Milestone 9: reconstruct_warm_state() correctness.

Verifies two things against the real offline batch pipeline on synthetic trades:
  1. The reconstructed LiveFeatureState/recent_scalar_scaled/recent_footprint tail values match
     what build_scalar_features/build_footprints_from_batches produce for the same history.
  2. Continuing live processing FROM the reconstructed state (feeding new "post-recovery"
     trades through LiveCandleAccumulator + update_with_valid_candle) produces results
     identical to running the offline pipeline once over the ENTIRE (history + continuation)
     trade stream - i.e. reconstruction is a seamless drop-in replacement for "the collector
     never stopped", which is the whole point of this module.
"""
import datetime as dt
import json
from dataclasses import asdict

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
from src.features.scaling import ScalarScalerParams, apply_scalar_scaler, scaler_params_to_dict
from src.live import state_reconstruction as sr
from src.live.live_candle_builder import LiveCandleAccumulator, RawTrade

INTERVAL_MS = DEFAULT_INTERVAL_MS
T0 = int(dt.datetime(2023, 11, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
N_HISTORY_CANDLES = 60
N_CONTINUATION_CANDLES = 20
N_CANDLES = N_HISTORY_CANDLES + N_CONTINUATION_CANDLES
SEQUENCE_LENGTH = 4
MINIMUM_WARMUP_CANDLES = 10

CALIBRATION = GridCalibration(range_bps=50.0, number_of_bins=9, range_quantile=0.995,
                               range_rounding_bps=1.0, fit_start_ms=T0, fit_end_ms=T0 + 1,
                               candle_count_used=1)
SCALAR_CONFIG = ScalarFeatureConfig(
    volume_half_life=8, record_count_half_life=8, volatility_short_half_life=4,
    volatility_long_half_life=16, sigma_floor=1e-7, minimum_warmup_candles=MINIMUM_WARMUP_CANDLES,
)
SCALER_PARAMS = ScalarScalerParams(
    center={name: 0.0 for name in SCALAR_FEATURE_NAMES},
    scale={name: 1.0 for name in SCALAR_FEATURE_NAMES},
    iqr={name: 1.0 for name in SCALAR_FEATURE_NAMES},
    clip_min=-8.0, clip_max=8.0, scale_floor=1e-6,
    fit_start_ms=T0, fit_end_ms=T0 + 1, feature_names=tuple(SCALAR_FEATURE_NAMES),
)


def _generate_synthetic_trades(rng, n_candles, min_trades=20, max_trades=60):
    rows = []
    agg_id = 0
    price = 30000.0
    for k in range(n_candles):
        candle_start = T0 + k * INTERVAL_MS
        if k in (7, 43):  # deliberately empty candles, one in history, one in continuation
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


def _offline_pipeline_full(rows):
    price = pa.array([r["price"] for r in rows], type=pa.float64())
    quantity = pa.array([r["quantity"] for r in rows], type=pa.float64())
    canonical = pa.table({
        "agg_trade_id": pa.array([r["agg_trade_id"] for r in rows], type=pa.int64()),
        "price": price, "quantity": quantity,
        "first_trade_id": pa.array([r["first_trade_id"] for r in rows], type=pa.int64()),
        "last_trade_id": pa.array([r["last_trade_id"] for r in rows], type=pa.int64()),
        "transact_time_ms": pa.array([r["transact_time_ms"] for r in rows], type=pa.int64()),
        "is_buyer_maker": pa.array([r["is_buyer_maker"] for r in rows], type=pa.bool_()),
        "quote_notional": pa.array(np.asarray(price.to_numpy()) * np.asarray(quantity.to_numpy()),
                                    type=pa.float64()),
        "aggressor_sign": pa.array(
            [aggressor_sign_from_is_buyer_maker(r["is_buyer_maker"]) for r in rows], type=pa.int8()),
    })
    coverage = HistoryCoverage(start_ms=T0, end_ms_exclusive=T0 + N_CANDLES * INTERVAL_MS)
    candles, _ = build_candles(canonical, "TEST", 2023, 11, coverage, interval_ms=INTERVAL_MS)
    enriched = build_enriched_trades(canonical, candles, interval_ms=INTERVAL_MS)
    footprints = build_footprints_from_batches([enriched], candles, CALIBRATION, INTERVAL_MS)
    scalars = build_scalar_features(candles, footprints.lower_overflow_fraction,
                                     footprints.upper_overflow_fraction, SCALAR_CONFIG)
    return candles, footprints, scalars


def _write_fake_feature_artifact(tmp_path, artifact_id="fakeartifact"):
    feature_dir = tmp_path / "features" / "symbol=TEST" / f"artifact={artifact_id}"
    feature_dir.mkdir(parents=True)
    transform = {
        "symbol": "TEST",
        "artifact_id": artifact_id,
        "grid_calibration": asdict(CALIBRATION),
        "scaler": scaler_params_to_dict(SCALER_PARAMS),
        "rolling_config": {
            "volume_half_life": SCALAR_CONFIG.volume_half_life,
            "record_count_half_life": SCALAR_CONFIG.record_count_half_life,
            "volatility_short_half_life": SCALAR_CONFIG.volatility_short_half_life,
            "volatility_long_half_life": SCALAR_CONFIG.volatility_long_half_life,
            "sigma_floor": SCALAR_CONFIG.sigma_floor,
            "minimum_warmup_candles": SCALAR_CONFIG.minimum_warmup_candles,
        },
        "footprint_config": {"epsilon": 1e-12},
    }
    (feature_dir / "feature_transform.json").write_text(json.dumps(transform))
    return feature_dir.parent.parent


def test_reconstructed_tail_state_matches_offline(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    all_rows = _generate_synthetic_trades(rng, N_CANDLES)
    history_rows = [r for r in all_rows if r["transact_time_ms"] < T0 + N_HISTORY_CANDLES * INTERVAL_MS]

    _, offline_footprints, offline_scalars_raw = _offline_pipeline_full(all_rows)
    offline_scalars = apply_scalar_scaler(offline_scalars_raw, SCALER_PARAMS)

    features_root = _write_fake_feature_artifact(tmp_path)
    monkeypatch.setattr(sr, "verify_bundle", lambda path, artifact_id: True)
    monkeypatch.setattr(sr, "fetch_agg_trades_window",
                         lambda symbol, start_ms, end_ms, **kw: [RawTrade(**r) for r in history_rows])

    up_to_ms = T0 + N_HISTORY_CANDLES * INTERVAL_MS
    warm = sr.reconstruct_warm_state(
        "TEST", {"feature_artifact_id": "fakeartifact", "sequence_length": SEQUENCE_LENGTH},
        up_to_ms, features_root=features_root, label_volatility_half_life=6.0)

    assert warm.next_expected_candle_start_ms == up_to_ms
    # Formula-level parity between live_sigma_label_step and compute_sigma_label is already
    # proven in test_triple_barrier.py::test_live_sigma_label_step_matches_compute_sigma_label;
    # here just check reconstruct_warm_state actually wires it up when requested.
    assert warm.sigma_label_state is not None
    assert np.isfinite(warm.sigma_label_state.ewma_prev)
    assert warm.sigma_label_state.ewma_prev >= 0
    assert warm.sigma_label_state.prev_close > 0
    last_idx = N_HISTORY_CANDLES - 1  # index 59, the last history candle (not empty)
    offline_row = offline_scalars.slice(last_idx, 1).to_pylist()[0]
    assert offline_row["is_valid"]

    assert warm.recent_scalar_scaled.shape == (SEQUENCE_LENGTH, len(SCALAR_FEATURE_NAMES))
    assert warm.recent_footprint.shape == (SEQUENCE_LENGTH, 2, CALIBRATION.number_of_bins)

    for offset in range(SEQUENCE_LENGTH):
        idx = last_idx - SEQUENCE_LENGTH + 1 + offset
        offline_row = offline_scalars.slice(idx, 1).to_pylist()[0]
        for j, name in enumerate(SCALAR_FEATURE_NAMES):
            assert warm.recent_scalar_scaled[offset, j] == pytest.approx(
                offline_row[f"{name}_scaled"], rel=1e-5, abs=1e-5,
            )
        np.testing.assert_allclose(warm.recent_footprint[offset, 0],
                                    offline_footprints.volume_shape[idx], atol=1e-5)
        np.testing.assert_allclose(warm.recent_footprint[offset, 1],
                                    offline_footprints.delta_shape[idx], atol=1e-5)


def test_continuation_from_reconstructed_state_matches_full_offline_run(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    all_rows = _generate_synthetic_trades(rng, N_CANDLES)
    history_rows = [r for r in all_rows if r["transact_time_ms"] < T0 + N_HISTORY_CANDLES * INTERVAL_MS]
    continuation_rows = [r for r in all_rows if r["transact_time_ms"] >= T0 + N_HISTORY_CANDLES * INTERVAL_MS]

    _, offline_footprints, offline_scalars = _offline_pipeline_full(all_rows)
    offline_is_valid = offline_scalars.column("is_valid").to_pylist()

    features_root = _write_fake_feature_artifact(tmp_path)
    monkeypatch.setattr(sr, "verify_bundle", lambda path, artifact_id: True)
    monkeypatch.setattr(sr, "fetch_agg_trades_window",
                         lambda symbol, start_ms, end_ms, **kw: [RawTrade(**r) for r in history_rows])

    up_to_ms = T0 + N_HISTORY_CANDLES * INTERVAL_MS
    warm = sr.reconstruct_warm_state(
        "TEST", {"feature_artifact_id": "fakeartifact", "sequence_length": SEQUENCE_LENGTH},
        up_to_ms, features_root=features_root)

    from src.live.rolling_feature_state import update_with_invalid_candle, update_with_valid_candle

    accumulator = LiveCandleAccumulator(CALIBRATION,
                                         next_expected_candle_start_ms=warm.next_expected_candle_start_ms,
                                         interval_ms=INTERVAL_MS)
    state = warm.feature_state

    trade_iter = iter(continuation_rows)
    row = next(trade_iter, None)
    now_ms = up_to_ms
    end_ms = T0 + N_CANDLES * INTERVAL_MS
    grace_ms = 0
    results = {}
    while now_ms <= end_ms:
        while row is not None and row["transact_time_ms"] < now_ms:
            accumulator.ingest_trade(RawTrade(**row))
            row = next(trade_iter, None)
        for finalized in accumulator.maybe_finalize(now_ms, grace_ms):
            idx = (finalized.candle_start_ms - T0) // INTERVAL_MS
            if not finalized.is_valid:
                state = update_with_invalid_candle(state)
                results[idx] = None
                continue
            state, scalar_row, (volume_shape, delta_shape) = update_with_valid_candle(
                state, finalized.candle, finalized.buy_grid, finalized.sell_grid,
                finalized.lower_overflow, finalized.upper_overflow, SCALAR_CONFIG, SCALER_PARAMS,
                minimum_warmup_candles=MINIMUM_WARMUP_CANDLES,
            )
            results[idx] = (scalar_row, volume_shape, delta_shape)
        now_ms += INTERVAL_MS
    assert row is None

    for idx in range(N_HISTORY_CANDLES, N_CANDLES):
        if not offline_is_valid[idx]:
            assert results[idx] is None
            continue
        scalar_row, volume_shape, delta_shape = results[idx]
        offline_row = offline_scalars.slice(idx, 1).to_pylist()[0]
        for name in SCALAR_FEATURE_NAMES:
            off_val = offline_row[name]
            live_val = scalar_row.raw[name]
            if np.isnan(off_val):
                assert np.isnan(live_val)
            else:
                assert live_val == pytest.approx(off_val, rel=1e-5, abs=1e-5), (
                    f"{name} at candle {idx}: offline={off_val} live={live_val}")
        np.testing.assert_allclose(volume_shape, offline_footprints.volume_shape[idx], atol=1e-5)
        np.testing.assert_allclose(delta_shape, offline_footprints.delta_shape[idx], atol=1e-5)
