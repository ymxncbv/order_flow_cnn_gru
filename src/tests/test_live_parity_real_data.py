"""Milestone 9's critical Phase 9 deliverable: offline/live parity against REAL,
already-ingested BTCUSDT Bronze data (deterministic, no network - the raw archive was
downloaded and verified back in Milestone 1). Replays real canonical trades through the live
collector's code path (LiveCandleAccumulator, update_with_valid_candle, live_sigma_label_step)
exactly as if streamed, and diffs candle OHLCV, all 16 scaled scalar features, and the
footprint volume/delta shapes against the offline batch pipeline's output for the identical
window - using the REAL frozen feature artifact 70f781805417's own grid calibration, rolling
config, and scaler (from a real Milestone 8 study generation already frozen on this project's
real data), never a synthetic/fabricated config.

The window used (2021-08-01, ~18 hours) falls inside that artifact's calibration_tail segment
(2021-08-01 to 2021-09-01), strictly before holdout_start_ms (2021-09-01) - not the sealed
HOLDOUT range - so this stays well clear of anything resembling final-test/HOLDOUT reuse.

Skipped automatically if this machine doesn't have the real Bronze partition on disk (e.g. a
fresh checkout that hasn't run Milestone 1 ingestion).
"""
import datetime as dt
import json

import numpy as np
import pyarrow as pa
import pytest

from src.candles.candle_builder import DEFAULT_INTERVAL_MS, build_candles_for_range
from src.candles.canonical import CanonicalStats, iter_canonical_batches
from src.candles.coverage import HistoryCoverage
from src.candles.enrichment import iter_enriched_batches
from src.common.paths import BRONZE_ROOT, FEATURES_ROOT
from src.features.calibration import GridCalibration
from src.features.footprint import build_footprints_from_batches
from src.features.scalars import SCALAR_FEATURE_NAMES, ScalarFeatureConfig, build_scalar_features
from src.features.scaling import ScalarScalerParams, apply_scalar_scaler
from src.live.live_candle_builder import LiveCandleAccumulator, RawTrade
from src.live.rolling_feature_state import (
    LiveFeatureState,
    update_with_invalid_candle,
    update_with_valid_candle,
)

SYMBOL = "BTCUSDT"
INTERVAL_MS = DEFAULT_INTERVAL_MS
YEAR, MONTH = 2021, 8
BRONZE_PATH = (BRONZE_ROOT / "aggtrades" / f"symbol={SYMBOL}" / f"year={YEAR}"
               / f"month={MONTH:02d}" / "part-000.parquet")
FEATURE_ARTIFACT_ID = "70f781805417"
FEATURE_TRANSFORM_PATH = (FEATURES_ROOT / f"symbol={SYMBOL}" / f"artifact={FEATURE_ARTIFACT_ID}"
                          / "feature_transform.json")

WINDOW_START_MS = int(dt.datetime(YEAR, MONTH, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
N_CANDLES = 220  # ~18.3 hours - comfortably past minimum_warmup_candles(128) + sequence_length(32)
WINDOW_END_MS = WINDOW_START_MS + N_CANDLES * INTERVAL_MS

pytestmark = pytest.mark.skipif(
    not (BRONZE_PATH.exists() and FEATURE_TRANSFORM_PATH.exists()),
    reason="real BTCUSDT Bronze data / feature artifact 70f781805417 not present on this machine",
)


def _load_real_config():
    transform = json.loads(FEATURE_TRANSFORM_PATH.read_text())
    calibration = GridCalibration(**transform["grid_calibration"])
    scaler_d = transform["scaler"]
    scaler = ScalarScalerParams(
        center=scaler_d["center"], scale=scaler_d["scale"], iqr=scaler_d["iqr"],
        clip_min=scaler_d["clip_min"], clip_max=scaler_d["clip_max"],
        scale_floor=scaler_d["scale_floor"], fit_start_ms=scaler_d["fit_start_ms"],
        fit_end_ms=scaler_d["fit_end_ms"], feature_names=tuple(scaler_d["feature_names"]),
    )
    rolling_config = transform["rolling_config"]
    footprint_config = transform["footprint_config"]
    scalar_config = ScalarFeatureConfig(
        volume_half_life=rolling_config["volume_half_life"],
        record_count_half_life=rolling_config["record_count_half_life"],
        volatility_short_half_life=rolling_config["volatility_short_half_life"],
        volatility_long_half_life=rolling_config["volatility_long_half_life"],
        sigma_floor=rolling_config["sigma_floor"],
        minimum_warmup_candles=rolling_config["minimum_warmup_candles"],
    )
    return calibration, scaler, scalar_config, footprint_config


def _load_real_canonical_window() -> pa.Table:
    stats = CanonicalStats()
    tables = []
    for batch in iter_canonical_batches(str(BRONZE_PATH), batch_size=500_000, stats=stats):
        table = pa.Table.from_batches([batch])
        tables.append(table)
        if table.column("transact_time_ms")[-1].as_py() >= WINDOW_END_MS:
            break
    combined = pa.concat_tables(tables).combine_chunks()
    ts = combined.column("transact_time_ms")
    import pyarrow.compute as pc

    mask = pc.and_(pc.greater_equal(ts, WINDOW_START_MS), pc.less(ts, WINDOW_END_MS))
    return combined.filter(mask).combine_chunks()


@pytest.fixture(scope="module")
def real_window():
    calibration, scaler, scalar_config, footprint_config = _load_real_config()
    canonical = _load_real_canonical_window()
    return canonical, calibration, scaler, scalar_config, footprint_config


def _offline_pipeline(canonical, calibration, scaler, scalar_config, footprint_config):
    coverage = HistoryCoverage(start_ms=WINDOW_START_MS, end_ms_exclusive=WINDOW_END_MS)
    candles, _ = build_candles_for_range(
        [canonical], SYMBOL, WINDOW_START_MS, WINDOW_END_MS, coverage, interval_ms=INTERVAL_MS)
    enriched = list(iter_enriched_batches([canonical], candles, INTERVAL_MS))
    footprints = build_footprints_from_batches(
        enriched, candles, calibration, interval_ms=INTERVAL_MS,
        epsilon=footprint_config["epsilon"])
    scalars_raw = build_scalar_features(
        candles, footprints.lower_overflow_fraction, footprints.upper_overflow_fraction,
        scalar_config)
    scalars = apply_scalar_scaler(scalars_raw, scaler)
    return candles, footprints, scalars


def _live_pipeline(canonical, calibration, scaler, scalar_config):
    accumulator = LiveCandleAccumulator(calibration, next_expected_candle_start_ms=WINDOW_START_MS,
                                        interval_ms=INTERVAL_MS)
    state = LiveFeatureState(
        volume_ewma_prev=0.0, count_ewma_prev=0.0, return_sq_short_ewma_prev=0.0,
        return_sq_long_ewma_prev=0.0, prev_close=None,
    )
    seeded = False
    live_rows = []
    grace_ms = 0

    n = canonical.num_rows
    agg_ids = canonical.column("agg_trade_id").to_numpy(zero_copy_only=False)
    prices = canonical.column("price").to_numpy(zero_copy_only=False)
    quantities = canonical.column("quantity").to_numpy(zero_copy_only=False)
    first_ids = canonical.column("first_trade_id").to_numpy(zero_copy_only=False)
    last_ids = canonical.column("last_trade_id").to_numpy(zero_copy_only=False)
    times = canonical.column("transact_time_ms").to_numpy(zero_copy_only=False)
    is_buyer_maker = canonical.column("is_buyer_maker").to_numpy(zero_copy_only=False)

    row_idx = 0
    now_ms = WINDOW_START_MS
    end_ms = WINDOW_END_MS + grace_ms
    while now_ms <= end_ms:
        while row_idx < n and times[row_idx] < now_ms:
            accumulator.ingest_trade(RawTrade(
                agg_trade_id=int(agg_ids[row_idx]), price=float(prices[row_idx]),
                quantity=float(quantities[row_idx]), first_trade_id=int(first_ids[row_idx]),
                last_trade_id=int(last_ids[row_idx]), transact_time_ms=int(times[row_idx]),
                is_buyer_maker=bool(is_buyer_maker[row_idx]),
            ))
            row_idx += 1
        for finalized in accumulator.maybe_finalize(now_ms, grace_ms):
            if not finalized.is_valid:
                state = update_with_invalid_candle(state)
                live_rows.append(None)
                continue
            if not seeded:
                state.volume_ewma_prev = finalized.candle.quote_volume
                state.count_ewma_prev = float(finalized.candle.count)
                seeded = True
            state, scalar_row, footprint_row = update_with_valid_candle(
                state, finalized.candle, finalized.buy_grid, finalized.sell_grid,
                finalized.lower_overflow, finalized.upper_overflow, scalar_config, scaler,
                minimum_warmup_candles=scalar_config.minimum_warmup_candles,
            )
            live_rows.append((finalized, scalar_row, footprint_row))
        now_ms += INTERVAL_MS

    assert row_idx == n, (
        f"real trade stream extends past the test's candle grid ({n - row_idx} rows unconsumed)"
    )
    return live_rows


def test_real_candle_ohlcv_matches_offline(real_window):
    canonical, calibration, scaler, scalar_config, footprint_config = real_window
    candles, _, _ = _offline_pipeline(canonical, calibration, scaler, scalar_config, footprint_config)
    live_rows = _live_pipeline(canonical, calibration, scaler, scalar_config)

    assert len(live_rows) == N_CANDLES
    n_valid = 0
    for k in range(N_CANDLES):
        offline_row = candles.slice(k, 1).to_pylist()[0]
        live = live_rows[k]
        if not offline_row["is_valid"]:
            assert live is None
            continue
        n_valid += 1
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
    # Real BTCUSDT trading is continuous - this window should have zero empty candles.
    assert n_valid == N_CANDLES


def test_real_scalars_and_footprint_match_offline(real_window):
    canonical, calibration, scaler, scalar_config, footprint_config = real_window
    candles, footprints, scalars = _offline_pipeline(
        canonical, calibration, scaler, scalar_config, footprint_config)
    live_rows = _live_pipeline(canonical, calibration, scaler, scalar_config)

    is_valid = candles.column("is_valid").to_pylist()
    warmup_checked = 0
    for k in range(N_CANDLES):
        if not is_valid[k]:
            assert live_rows[k] is None
            continue
        _, scalar_row, (volume_shape, delta_shape) = live_rows[k]
        offline_scalars = scalars.slice(k, 1).to_pylist()[0]

        for name in SCALAR_FEATURE_NAMES:
            off_val = offline_scalars[f"{name}_scaled"]
            live_val = scalar_row.scaled[name]
            if np.isnan(off_val):
                assert np.isnan(live_val), f"{name} at candle {k}: offline nan, live {live_val}"
            else:
                assert live_val == pytest.approx(off_val, rel=1e-6, abs=1e-6), (
                    f"{name} at candle {k}: offline={off_val} live={live_val}")

        assert scalar_row.warmup_complete == offline_scalars["warmup_complete"]
        if offline_scalars["warmup_complete"]:
            warmup_checked += 1
        np.testing.assert_allclose(volume_shape, footprints.volume_shape[k], atol=1e-5)
        np.testing.assert_allclose(delta_shape, footprints.delta_shape[k], atol=1e-5)

    # Real proof this test actually exercised the post-warmup, model-input-ready code path.
    assert warmup_checked > 0
