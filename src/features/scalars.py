"""ScalarFeatureBuilder (systemplan.txt sections 13, 14): the 16 scalar features, computed
causally over the sequence of *valid* candles only (invalid/missing candles do not advance
rolling state - there is nothing real to update the baseline with, and the spec is explicit
that a missing candle is not the same condition as a valid candle with typical stats).

Section 13.1's critical ordering (read baseline from ewma_{t-1} BEFORE updating with x_t) is
enforced directly by construction: ewma_baseline_and_series returns the pre-update baseline
series as its primary output, never a value that has already absorbed x_t.

Operates on the in-memory candle table only (small - tens of thousands of rows even across a
full symbol history), so no streaming/batching concern here, unlike FootprintBuilder.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

SCALAR_FEATURE_NAMES = [
    "volume_surprise", "delta_ratio", "aggregate_record_count_surprise",
    "return_open_close_scaled", "range_scaled", "signed_body_to_range",
    "close_location_centered", "vwap_offset_scaled", "lower_overflow_fraction",
    "upper_overflow_fraction", "volatility_ratio_short_long", "momentum_4_scaled",
    "momentum_12_scaled", "momentum_48_scaled", "time_of_day_sin", "time_of_day_cos",
]


@dataclass(frozen=True)
class ScalarFeatureConfig:
    volume_half_life: float
    record_count_half_life: float
    volatility_short_half_life: float
    volatility_long_half_life: float
    sigma_floor: float
    minimum_warmup_candles: int
    momentum_lookbacks: tuple[int, ...] = (4, 12, 48)
    epsilon: float = 1e-12


def ewma_alpha(half_life: float) -> float:
    """Decay factor for a half-life-parameterized EWMA (13.1). Shared by the offline batch loop
    below and Milestone 9's live incremental updater (src.live.rolling_feature_state) so both
    ever compute alpha identically from the same half_life config value."""
    return 1 - np.exp(np.log(0.5) / half_life)


def ewma_step(prev: float, x_new: float, alpha: float) -> float:
    """One EWMA update step - the exact single-step recurrence ewma_baseline_and_series loops
    below, factored out so Milestone 9's live path calls this identical one-line formula per new
    candle, incrementally, instead of a separately-written (and possibly drifting) live version.
    Returns the NEW ewma value given the previous one and a fresh observation."""
    return alpha * x_new + (1 - alpha) * prev


def ewma_baseline_and_series(x: np.ndarray, half_life: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns (baseline, ewma) where baseline[t] = ewma value as of t-1 (read BEFORE
    incorporating x[t]) and ewma[t] = alpha*x[t] + (1-alpha)*baseline[t]. Seeded with x[0] (not
    zero) so instantaneously-large series (e.g. quote_volume) don't produce a spurious huge
    "surprise" on the very first observations - those candles are masked out by warm-up anyway,
    so the seed choice only affects how quickly early, unused values settle, never any feature
    that could end up in a real sample."""
    alpha = ewma_alpha(half_life)
    n = len(x)
    baseline = np.empty(n, dtype=np.float64)
    ewma = np.empty(n, dtype=np.float64)
    prev = float(x[0]) if n > 0 else 0.0
    for t in range(n):
        baseline[t] = prev
        ewma[t] = ewma_step(prev, x[t], alpha)
        prev = ewma[t]
    return baseline, ewma


def _lag(x: np.ndarray, h: int) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=np.float64)
    if h < len(x):
        out[h:] = x[:-h]
    return out


def build_scalar_features(
    candles_table: pa.Table,
    lower_overflow_fraction: np.ndarray,
    upper_overflow_fraction: np.ndarray,
    config: ScalarFeatureConfig,
) -> pa.Table:
    """lower/upper_overflow_fraction must be full-length arrays aligned by position with
    candles_table (i.e. FootprintBuilder's output for the exact same candle grid)."""
    n = candles_table.num_rows
    is_valid = candles_table.column("is_valid").to_numpy(zero_copy_only=False)
    valid_idx = np.flatnonzero(is_valid)
    m = len(valid_idx)

    from src.features.history_state import causal_history_state

    out = {name: np.full(n, np.nan, dtype=np.float64) for name in SCALAR_FEATURE_NAMES}
    zero_range_flag = np.zeros(n, dtype=bool)
    # Single shared warm-up definition (see history_state.py) - PurgedFoldBuilder uses the
    # exact same helper, so sample-index and feature-artifact warm-up flags can never diverge.
    warmup_complete, _ = causal_history_state(is_valid, config.minimum_warmup_candles)

    if m > 0:
        open_ = candles_table.column("open").to_numpy(zero_copy_only=False)[valid_idx]
        high = candles_table.column("high").to_numpy(zero_copy_only=False)[valid_idx]
        low = candles_table.column("low").to_numpy(zero_copy_only=False)[valid_idx]
        close = candles_table.column("close").to_numpy(zero_copy_only=False)[valid_idx]
        quote_volume = candles_table.column("quote_volume").to_numpy(zero_copy_only=False)[valid_idx]
        delta_quote = candles_table.column("delta_quote").to_numpy(zero_copy_only=False)[valid_idx]
        record_count = candles_table.column("aggregate_record_count").to_numpy(zero_copy_only=False)[valid_idx]
        vwap = candles_table.column("vwap").to_numpy(zero_copy_only=False)[valid_idx]
        candle_start_ms = candles_table.column("candle_start_ms").to_numpy(zero_copy_only=False)[valid_idx]
        eps = config.epsilon

        # 01 volume_surprise
        volume_baseline, _ = ewma_baseline_and_series(quote_volume, config.volume_half_life)
        volume_surprise = np.log((quote_volume + eps) / (volume_baseline + eps))

        # 02 delta_ratio
        delta_ratio = delta_quote / (quote_volume + eps)

        # 03 aggregate_record_count_surprise
        count_baseline, _ = ewma_baseline_and_series(record_count.astype(np.float64),
                                                        config.record_count_half_life)
        aggregate_record_count_surprise = np.log((record_count + 1) / (count_baseline + 1))

        # 14.4 close-to-close volatility (past-only, feeds several features below)
        return_cc = np.full(m, np.nan, dtype=np.float64)
        return_cc[1:] = np.log(close[1:] / close[:-1])
        return_cc_sq = np.nan_to_num(return_cc ** 2, nan=0.0)
        sigma_short_baseline, _ = ewma_baseline_and_series(return_cc_sq, config.volatility_short_half_life)
        sigma_long_baseline, _ = ewma_baseline_and_series(return_cc_sq, config.volatility_long_half_life)
        sigma_short = np.sqrt(sigma_short_baseline)
        sigma_long = np.sqrt(sigma_long_baseline)
        sigma_effective = np.maximum(sigma_long, config.sigma_floor)

        # 04 return_open_close_scaled
        return_open_close_scaled = np.log(close / open_) / (sigma_effective + eps)

        # 05 range_scaled
        range_log = np.log(high / low)
        range_scaled = range_log / (sigma_effective + eps)

        # 06 signed_body_to_range (clipped to [-1, 1])
        signed_body_to_range = np.clip(np.log(close / open_) / (range_log + eps), -1.0, 1.0)

        # 07 close_location_centered (zero-range candle -> 0 + diagnostic flag)
        range_width = high - low
        is_zero_range = range_width <= 0
        close_location_centered = np.where(
            is_zero_range, 0.0, 2.0 * ((close - low) / (range_width + eps)) - 1.0
        )

        # 08 vwap_offset_scaled
        vwap_offset_scaled = np.log(vwap / open_) / (sigma_effective + eps)

        # 11 volatility_ratio_short_long
        volatility_ratio_short_long = np.log((sigma_short + eps) / (sigma_long + eps))

        # 12-14 momentum
        momentum = {}
        for h in config.momentum_lookbacks:
            close_lag_h = _lag(close, h)
            with np.errstate(invalid="ignore", divide="ignore"):
                momentum[h] = np.log(close / close_lag_h) / (sigma_effective * np.sqrt(h) + eps)

        # 15-16 time-of-day (deterministic from the candle's own timestamp - no leakage risk)
        minute_of_day = (candle_start_ms // 60_000) % 1440
        time_of_day_sin = np.sin(2 * np.pi * minute_of_day / 1440)
        time_of_day_cos = np.cos(2 * np.pi * minute_of_day / 1440)

        out["volume_surprise"][valid_idx] = volume_surprise
        out["delta_ratio"][valid_idx] = delta_ratio
        out["aggregate_record_count_surprise"][valid_idx] = aggregate_record_count_surprise
        out["return_open_close_scaled"][valid_idx] = return_open_close_scaled
        out["range_scaled"][valid_idx] = range_scaled
        out["signed_body_to_range"][valid_idx] = signed_body_to_range
        out["close_location_centered"][valid_idx] = close_location_centered
        out["vwap_offset_scaled"][valid_idx] = vwap_offset_scaled
        out["lower_overflow_fraction"][valid_idx] = lower_overflow_fraction[valid_idx]
        out["upper_overflow_fraction"][valid_idx] = upper_overflow_fraction[valid_idx]
        out["volatility_ratio_short_long"][valid_idx] = volatility_ratio_short_long
        out["momentum_4_scaled"][valid_idx] = momentum[4]
        out["momentum_12_scaled"][valid_idx] = momentum[12]
        out["momentum_48_scaled"][valid_idx] = momentum[48]
        out["time_of_day_sin"][valid_idx] = time_of_day_sin
        out["time_of_day_cos"][valid_idx] = time_of_day_cos
        zero_range_flag[valid_idx] = is_zero_range

    columns = {
        "candle_start_ms": candles_table.column("candle_start_ms"),
        "is_valid": candles_table.column("is_valid"),
        "warmup_complete": pa.array(warmup_complete, type=pa.bool_()),
        "zero_range_flag": pa.array(zero_range_flag, type=pa.bool_()),
    }
    for name in SCALAR_FEATURE_NAMES:
        columns[name] = pa.array(out[name], type=pa.float64())
    return pa.table(columns)
