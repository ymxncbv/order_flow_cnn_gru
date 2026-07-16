"""LiveFeatureState (systemplan.txt sections 13, 14, 33.5): the small, bounded, persistable
rolling state needed to compute the 16 scalar features and normalized footprint incrementally,
one newly-finalized candle at a time - reusing the exact per-step formulas the offline batch
path (src.features.scalars, src.features.footprint) uses, via the shared `ewma_step`/`ewma_alpha`
primitives (src.features.scalars) and `apply_scalar_scaler` (src.features.scaling), never a
separately-derived live formula (section 5's parity rule).

The state this module tracks is intentionally small and O(1) per candle: four EWMA "prev"
scalars, a bounded (<=48-element) deque of recent VALID candles' closes for momentum lookback,
and two running integers for warm-up/valid-run-length bookkeeping (mirroring
src.features.history_state.causal_history_state's own recurrence). It is always constructed
once via src.live.state_reconstruction.reconstruct_warm_state (which derives correct starting
values by running the real offline batch pipeline over backfilled history) - this module only
ever advances that state forward, never seeds it from scratch.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa

from src.candles.candle_builder import OpenCandle
from src.features.calibration import GridCalibration
from src.features.scalars import SCALAR_FEATURE_NAMES, ScalarFeatureConfig, ewma_alpha, ewma_step
from src.features.scaling import ScalarScalerParams, apply_scalar_scaler

MOMENTUM_HISTORY_LEN = 48  # max(momentum_lookbacks) in the frozen ScalarFeatureConfig, by convention


@dataclass
class LiveFeatureState:
    volume_ewma_prev: float
    count_ewma_prev: float
    return_sq_short_ewma_prev: float
    return_sq_long_ewma_prev: float
    prev_close: float | None
    recent_valid_closes: deque = field(default_factory=lambda: deque(maxlen=MOMENTUM_HISTORY_LEN))
    valid_count_prior: int = 0     # count of valid candles STRICTLY BEFORE the next one
    current_run_length: int = 0    # consecutive valid candles ending at the last-seen candle


@dataclass
class LiveScalarRow:
    raw: dict                 # {feature_name: float}, unscaled - matches scalars.parquet columns
    scaled: dict               # {feature_name: float}, after apply_scalar_scaler
    warmup_complete: bool
    valid_run_length: int
    zero_range_flag: bool


def update_with_invalid_candle(state: LiveFeatureState) -> LiveFeatureState:
    """An invalid (no-trade) candle never advances EWMA baselines or the momentum history -
    exactly like the offline path, where invalid candles are excluded from the `x` array passed
    to ewma_baseline_and_series entirely. Only the run-length resets to 0 (causal_history_state:
    run_length[k] = 0 when is_valid[k] is False); valid_count_prior is untouched since this
    candle contributes nothing to "count of valid candles seen so far"."""
    return LiveFeatureState(
        volume_ewma_prev=state.volume_ewma_prev,
        count_ewma_prev=state.count_ewma_prev,
        return_sq_short_ewma_prev=state.return_sq_short_ewma_prev,
        return_sq_long_ewma_prev=state.return_sq_long_ewma_prev,
        prev_close=state.prev_close,
        recent_valid_closes=state.recent_valid_closes,
        valid_count_prior=state.valid_count_prior,
        current_run_length=0,
    )


def update_with_valid_candle(
    state: LiveFeatureState, candle: OpenCandle, raw_buy_grid: np.ndarray, raw_sell_grid: np.ndarray,
    raw_lower_overflow: float, raw_upper_overflow: float, config: ScalarFeatureConfig,
    scaler_params: ScalarScalerParams, minimum_warmup_candles: int,
) -> tuple[LiveFeatureState, LiveScalarRow, tuple[np.ndarray, np.ndarray]]:
    """Computes one new scalar+footprint row using the SAME formulas as
    src.features.scalars.build_scalar_features / src.features.footprint.build_footprints_from_batches,
    one candle at a time, and returns the advanced state. Returns (new_state, scalar_row,
    (volume_shape[K], delta_shape[K]))."""
    eps = config.epsilon
    quote_volume = candle.quote_volume
    delta_quote = candle.buy_quote - candle.sell_quote
    vwap = candle.quote_volume / candle.base_volume if candle.base_volume > 0 else 0.0

    # 01 volume_surprise - baseline is the PRE-update EWMA value (13.1's read-before-update rule)
    volume_baseline = state.volume_ewma_prev
    volume_surprise = float(np.log((quote_volume + eps) / (volume_baseline + eps)))
    new_volume_ewma = ewma_step(volume_baseline, quote_volume, ewma_alpha(config.volume_half_life))

    # 02 delta_ratio
    delta_ratio = float(delta_quote / (quote_volume + eps))

    # 03 aggregate_record_count_surprise
    count_baseline = state.count_ewma_prev
    record_count = float(candle.count)
    aggregate_record_count_surprise = float(np.log((record_count + 1) / (count_baseline + 1)))
    new_count_ewma = ewma_step(count_baseline, record_count, ewma_alpha(config.record_count_half_life))

    # 14.4 close-to-close volatility (past-only)
    if state.prev_close is None:
        return_cc_sq = 0.0  # matches offline's np.nan_to_num(return_cc**2, nan=0.0) for row 0
    else:
        return_cc = float(np.log(candle.close / state.prev_close))
        return_cc_sq = return_cc ** 2
    sigma_short_baseline = state.return_sq_short_ewma_prev
    sigma_long_baseline = state.return_sq_long_ewma_prev
    sigma_short = float(np.sqrt(sigma_short_baseline))
    sigma_long = float(np.sqrt(sigma_long_baseline))
    sigma_effective = max(sigma_long, config.sigma_floor)
    new_sigma_short_ewma = ewma_step(sigma_short_baseline, return_cc_sq,
                                      ewma_alpha(config.volatility_short_half_life))
    new_sigma_long_ewma = ewma_step(sigma_long_baseline, return_cc_sq,
                                     ewma_alpha(config.volatility_long_half_life))

    # 04 return_open_close_scaled
    return_open_close_scaled = float(np.log(candle.close / candle.open) / (sigma_effective + eps))

    # 05 range_scaled
    range_log = float(np.log(candle.high / candle.low))
    range_scaled = range_log / (sigma_effective + eps)

    # 06 signed_body_to_range (clipped to [-1, 1])
    signed_body_to_range = float(np.clip(
        np.log(candle.close / candle.open) / (range_log + eps), -1.0, 1.0))

    # 07 close_location_centered (zero-range candle -> 0 + diagnostic flag)
    range_width = candle.high - candle.low
    is_zero_range = range_width <= 0
    close_location_centered = 0.0 if is_zero_range else float(
        2.0 * ((candle.close - candle.low) / (range_width + eps)) - 1.0)

    # 08 vwap_offset_scaled
    vwap_offset_scaled = float(np.log(vwap / candle.open) / (sigma_effective + eps))

    # 11 volatility_ratio_short_long
    volatility_ratio_short_long = float(np.log((sigma_short + eps) / (sigma_long + eps)))

    # 12-14 momentum - lookback over VALID candles only (state.recent_valid_closes), matching
    # offline's momentum computed on the valid-only-filtered close series.
    closes_history = list(state.recent_valid_closes)
    momentum: dict[int, float] = {}
    for h in config.momentum_lookbacks:
        if len(closes_history) >= h:
            close_lag_h = closes_history[-h]
            with np.errstate(invalid="ignore", divide="ignore"):
                momentum[h] = float(np.log(candle.close / close_lag_h)
                                     / (sigma_effective * np.sqrt(h) + eps))
        else:
            momentum[h] = float("nan")

    # 15-16 time-of-day (deterministic from the candle's own timestamp)
    minute_of_day = (candle.candle_start_ms // 60_000) % 1440
    time_of_day_sin = float(np.sin(2 * np.pi * minute_of_day / 1440))
    time_of_day_cos = float(np.cos(2 * np.pi * minute_of_day / 1440))

    # Footprint normalization (build_footprints_from_batches's exact denom/shape formulas)
    denom = quote_volume + eps
    volume_shape = ((raw_buy_grid + raw_sell_grid) / denom).astype(np.float32)
    delta_shape = ((raw_buy_grid - raw_sell_grid) / denom).astype(np.float32)
    lower_overflow_fraction = float(raw_lower_overflow / (quote_volume + eps))
    upper_overflow_fraction = float(raw_upper_overflow / (quote_volume + eps))

    raw_values = {
        "volume_surprise": volume_surprise, "delta_ratio": delta_ratio,
        "aggregate_record_count_surprise": aggregate_record_count_surprise,
        "return_open_close_scaled": return_open_close_scaled, "range_scaled": range_scaled,
        "signed_body_to_range": signed_body_to_range,
        "close_location_centered": close_location_centered,
        "vwap_offset_scaled": vwap_offset_scaled,
        "lower_overflow_fraction": lower_overflow_fraction,
        "upper_overflow_fraction": upper_overflow_fraction,
        "volatility_ratio_short_long": volatility_ratio_short_long,
        "momentum_4_scaled": momentum[4], "momentum_12_scaled": momentum[12],
        "momentum_48_scaled": momentum[48],
        "time_of_day_sin": time_of_day_sin, "time_of_day_cos": time_of_day_cos,
    }

    # Reuse apply_scalar_scaler verbatim (rather than re-deriving the clip/center/scale formula)
    # by wrapping this single row in a length-1 table, exactly like the offline batch call.
    row_table = pa.table({name: pa.array([raw_values[name]], type=pa.float64())
                           for name in SCALAR_FEATURE_NAMES})
    scaled_table = apply_scalar_scaler(row_table, scaler_params)
    scaled_values = {name: float(scaled_table.column(f"{name}_scaled")[0].as_py())
                      for name in SCALAR_FEATURE_NAMES}

    warmup_complete = state.valid_count_prior >= minimum_warmup_candles

    new_recent_closes = deque(state.recent_valid_closes, maxlen=MOMENTUM_HISTORY_LEN)
    new_recent_closes.append(candle.close)

    new_state = LiveFeatureState(
        volume_ewma_prev=new_volume_ewma, count_ewma_prev=new_count_ewma,
        return_sq_short_ewma_prev=new_sigma_short_ewma, return_sq_long_ewma_prev=new_sigma_long_ewma,
        prev_close=candle.close, recent_valid_closes=new_recent_closes,
        valid_count_prior=state.valid_count_prior + 1,
        current_run_length=state.current_run_length + 1,
    )
    scalar_row = LiveScalarRow(
        raw=raw_values, scaled=scaled_values, warmup_complete=warmup_complete,
        valid_run_length=new_state.current_run_length, zero_range_flag=is_zero_range,
    )
    return new_state, scalar_row, (volume_shape, delta_shape)
