"""Milestone 9's recovery/warm-up reconstruction (systemplan.txt section 5's parity rule +
this project's standing bounded-memory-streaming expectation).

reconstruct_warm_state() is called both at collector startup AND after any detected gap/
restart - recovery is not a separate code path, just this same function triggered by a
different event. It backfills recent trade history via REST and runs the EXISTING offline
batch pipeline UNMODIFIED (build_candles_for_range, iter_enriched_batches,
build_footprints_from_batches, build_scalar_features, apply_scalar_scaler with the frozen
ScalarScalerParams) to produce a correctness-by-construction LiveFeatureState plus the last
`sequence_length` valid candles' ready-to-infer scalar/footprint rows. No candle-aggregation,
bucket-assignment, EWMA, or scaling formula is re-derived here - only the frozen feature
artifact's own transform is loaded and replayed.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import requests

from src.candles.aggressor import aggressor_sign_column
from src.candles.candle_builder import DEFAULT_INTERVAL_MS, build_candles_for_range
from src.candles.coverage import HistoryCoverage
from src.candles.enrichment import iter_enriched_batches
from src.common.artifacts import verify_bundle
from src.common.paths import FEATURES_ROOT
from src.features.build import FEATURE_TRANSFORM_FILENAME
from src.features.build import artifact_dir as feature_artifact_dir
from src.features.calibration import GridCalibration
from src.features.footprint import build_footprints_from_batches
from src.features.history_state import causal_history_state
from src.features.scalars import (
    SCALAR_FEATURE_NAMES,
    ScalarFeatureConfig,
    build_scalar_features,
    ewma_baseline_and_series,
)
from src.features.scaling import ScalarScalerParams, apply_scalar_scaler
from src.labels.triple_barrier import LiveSigmaLabelState
from src.live.aggtrade_rest_backfill import fetch_agg_trades_window
from src.live.live_candle_builder import RawTrade
from src.live.rolling_feature_state import MOMENTUM_HISTORY_LEN, LiveFeatureState


class WarmStateReconstructionError(RuntimeError):
    """The frozen feature artifact could not be loaded/verified, or the REST-backfilled window
    does not contain enough valid, contiguous history to reconstruct a starting state - a
    caller should widen the backfill window (or, mid-stream, keep waiting) rather than start
    from an under-warmed or fabricated state."""


@dataclass
class WarmState:
    feature_state: LiveFeatureState
    calibration: GridCalibration
    scaler: ScalarScalerParams
    scalar_config: ScalarFeatureConfig
    footprint_epsilon: float
    recent_scalar_scaled: np.ndarray   # [T, 16] float32, chronological, last T valid candles
    recent_footprint: np.ndarray       # [T, 2, K] float32
    next_expected_candle_start_ms: int
    last_processed_agg_trade_id: int
    sigma_label_state: "LiveSigmaLabelState | None" = None


def _raw_trades_to_canonical_table(trades: list[RawTrade]) -> pa.Table:
    """A small-scale, in-memory analogue of src.candles.canonical's sort+dedup contract - not a
    reuse of that module's own functions, which are either streaming-Parquet-oriented
    (iter_canonical_batches, built for ~100M-row monthly Bronze partitions) or explicitly
    documented as a small-data test-only reference (build_canonical_trades_reference). A live
    REST-backfilled window is at most a few thousand rows, so a direct sort + first-occurrence-
    wins dedup by agg_trade_id is enough: Binance's own id-ordered pagination should never
    actually produce a conflicting (same id, different fields) duplicate, only a possible exact
    repeat of one row at a page boundary."""
    if not trades:
        return pa.table({
            "agg_trade_id": pa.array([], type=pa.int64()),
            "price": pa.array([], type=pa.float64()),
            "quantity": pa.array([], type=pa.float64()),
            "transact_time_ms": pa.array([], type=pa.int64()),
            "is_buyer_maker": pa.array([], type=pa.bool_()),
            "quote_notional": pa.array([], type=pa.float64()),
            "aggressor_sign": pa.array([], type=pa.int8()),
        })

    table = pa.table({
        "agg_trade_id": pa.array([t.agg_trade_id for t in trades], type=pa.int64()),
        "price": pa.array([t.price for t in trades], type=pa.float64()),
        "quantity": pa.array([t.quantity for t in trades], type=pa.float64()),
        "transact_time_ms": pa.array([t.transact_time_ms for t in trades], type=pa.int64()),
        "is_buyer_maker": pa.array([t.is_buyer_maker for t in trades], type=pa.bool_()),
    })
    table = table.sort_by([("transact_time_ms", "ascending"), ("agg_trade_id", "ascending")])
    ids = table.column("agg_trade_id").to_numpy(zero_copy_only=False)
    keep = np.ones(len(ids), dtype=bool)
    keep[1:] = ids[1:] != ids[:-1]
    table = table.filter(pa.array(keep))

    quote_notional = pc.multiply(table.column("price"), table.column("quantity"))
    aggressor_sign = aggressor_sign_column(table.column("is_buyer_maker"))
    table = table.append_column("quote_notional", quote_notional)
    table = table.append_column("aggressor_sign", aggressor_sign)
    return table


def reconstruct_warm_state(
    symbol: str,
    frozen_decisions: dict,
    up_to_ms: int,
    *,
    features_root: Path = FEATURES_ROOT,
    session: "requests.Session | None" = None,
    lookback_safety_multiplier: int = 4,
    label_volatility_half_life: float | None = None,
) -> WarmState:
    """label_volatility_half_life: if provided, also warm-starts the LABEL sigma EWMA
    (src.labels.triple_barrier.LiveSigmaLabelState) - a separate half-life from the scalar
    features' own volatility EWMAs, used by src.live.ev_decision to reproduce
    compute_sigma_label's per-candle sigma at decision time. Omit only for callers that don't
    need EV decisions (e.g. a diagnostics-only reconstruction)."""
    feature_artifact_id = frozen_decisions["feature_artifact_id"]
    feature_dir = feature_artifact_dir(features_root, symbol, feature_artifact_id)
    if not verify_bundle(feature_dir, feature_artifact_id):
        raise WarmStateReconstructionError(
            f"frozen feature artifact {feature_artifact_id} at {feature_dir} is missing or "
            "fails hash verification"
        )
    transform = json.loads((feature_dir / FEATURE_TRANSFORM_FILENAME).read_text())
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
    minimum_warmup_candles = rolling_config["minimum_warmup_candles"]
    sequence_length = frozen_decisions["sequence_length"]
    interval_ms = DEFAULT_INTERVAL_MS

    needed_valid_candles = minimum_warmup_candles + sequence_length
    lookback_candles = needed_valid_candles * lookback_safety_multiplier + MOMENTUM_HISTORY_LEN
    range_end_ms = (up_to_ms // interval_ms) * interval_ms
    range_start_ms = range_end_ms - lookback_candles * interval_ms

    trades = fetch_agg_trades_window(symbol, range_start_ms, range_end_ms, session=session)
    if not trades:
        raise WarmStateReconstructionError(
            f"REST backfill returned zero trades for {symbol} in "
            f"[{range_start_ms}, {range_end_ms})"
        )
    canonical = _raw_trades_to_canonical_table(trades)

    coverage = HistoryCoverage(start_ms=range_start_ms, end_ms_exclusive=range_end_ms)
    candles_table, _ = build_candles_for_range(
        [canonical], symbol, range_start_ms, range_end_ms, coverage, interval_ms=interval_ms)

    is_valid = candles_table.column("is_valid").to_numpy(zero_copy_only=False)
    valid_idx = np.flatnonzero(is_valid)
    if len(valid_idx) < needed_valid_candles:
        raise WarmStateReconstructionError(
            f"only {len(valid_idx)} valid candles available in backfilled window, need at "
            f"least {needed_valid_candles} (minimum_warmup_candles={minimum_warmup_candles} + "
            f"sequence_length={sequence_length}) - widen the backfill window"
        )

    enriched_batches = list(iter_enriched_batches([canonical], candles_table, interval_ms))
    footprint_result = build_footprints_from_batches(
        enriched_batches, candles_table, calibration, interval_ms=interval_ms,
        epsilon=footprint_config["epsilon"],
    )
    scalar_table = build_scalar_features(
        candles_table, footprint_result.lower_overflow_fraction,
        footprint_result.upper_overflow_fraction, scalar_config,
    )
    scalar_table = apply_scalar_scaler(scalar_table, scaler)

    last_valid_pos = int(valid_idx[-1])
    window_start_pos = last_valid_pos - sequence_length + 1
    if window_start_pos < 0 or not np.all(is_valid[window_start_pos:last_valid_pos + 1]):
        raise WarmStateReconstructionError(
            f"the {sequence_length} candles ending at the most recent valid candle are not "
            "all valid - cannot assemble a starting sequence window (matches "
            "assemble_sequence_dataset's reject_sequences_with_invalid_candles contract)"
        )

    scalar_scaled_cols = np.stack(
        [scalar_table.column(f"{name}_scaled").to_numpy(zero_copy_only=False)
         for name in SCALAR_FEATURE_NAMES], axis=1,
    ).astype(np.float32)
    footprints_full = np.stack(
        [footprint_result.volume_shape, footprint_result.delta_shape], axis=1
    ).astype(np.float32)
    recent_scalar_scaled = scalar_scaled_cols[window_start_pos:last_valid_pos + 1]
    recent_footprint = footprints_full[window_start_pos:last_valid_pos + 1]

    quote_volume = candles_table.column("quote_volume").to_numpy(zero_copy_only=False)[valid_idx]
    record_count = candles_table.column("aggregate_record_count").to_numpy(
        zero_copy_only=False)[valid_idx].astype(np.float64)
    close = candles_table.column("close").to_numpy(zero_copy_only=False)[valid_idx]

    _, volume_ewma_series = ewma_baseline_and_series(quote_volume, rolling_config["volume_half_life"])
    _, count_ewma_series = ewma_baseline_and_series(record_count, rolling_config["record_count_half_life"])
    return_cc = np.full(len(valid_idx), np.nan, dtype=np.float64)
    return_cc[1:] = np.log(close[1:] / close[:-1])
    return_cc_sq = np.nan_to_num(return_cc ** 2, nan=0.0)
    _, sigma_short_series = ewma_baseline_and_series(
        return_cc_sq, rolling_config["volatility_short_half_life"])
    _, sigma_long_series = ewma_baseline_and_series(
        return_cc_sq, rolling_config["volatility_long_half_life"])

    _, run_length = causal_history_state(is_valid, minimum_warmup_candles)

    sigma_label_state = None
    if label_volatility_half_life is not None:
        _, label_ewma_series = ewma_baseline_and_series(return_cc_sq, label_volatility_half_life)
        sigma_label_state = LiveSigmaLabelState(
            ewma_prev=float(label_ewma_series[-1]), prev_close=float(close[-1]))

    recent_valid_closes = deque(
        close[-MOMENTUM_HISTORY_LEN:].tolist(), maxlen=MOMENTUM_HISTORY_LEN)

    feature_state = LiveFeatureState(
        volume_ewma_prev=float(volume_ewma_series[-1]),
        count_ewma_prev=float(count_ewma_series[-1]),
        return_sq_short_ewma_prev=float(sigma_short_series[-1]),
        return_sq_long_ewma_prev=float(sigma_long_series[-1]),
        prev_close=float(close[-1]),
        recent_valid_closes=recent_valid_closes,
        valid_count_prior=len(valid_idx),
        current_run_length=int(run_length[last_valid_pos]),
    )

    max_agg_trade_id = int(pc.max(canonical.column("agg_trade_id")).as_py())
    next_expected_candle_start_ms = int(candles_table.column("candle_end_ms")[-1].as_py())

    return WarmState(
        feature_state=feature_state, calibration=calibration, scaler=scaler,
        scalar_config=scalar_config, footprint_epsilon=footprint_config["epsilon"],
        recent_scalar_scaled=recent_scalar_scaled, recent_footprint=recent_footprint,
        next_expected_candle_start_ms=next_expected_candle_start_ms,
        last_processed_agg_trade_id=max_agg_trade_id,
        sigma_label_state=sigma_label_state,
    )
