"""DriftMonitor (systemplan.txt section 34): rolling, bounded-memory monitoring counters over
the live collector's own event/candle/prediction stream. Every counter here is a running
sum/count updated incrementally per event - no unbounded history is ever retained, except a
small fixed-size (deque, maxlen-bounded) sample used only for the one percentile statistic
34.3 asks for (95th percentile overflow-volume fraction), which cannot be computed from a
running mean alone.

The "live vs training distribution" comparison 34.2/34.3 ask for reuses the frozen study
generation's OWN feature_transform.json scaler (ScalarScalerParams' per-feature center/scale,
already loaded by src.live.ev_decision/state_reconstruction for scoring) as the training-
distribution reference - it was fit on the fit-window's own scalar distribution, so no separate
snapshot needs to be captured or persisted (34.3: "do not dynamically change R inside an active
model" - the calibration/scaler are likewise never refit here, only read).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from src.features.scaling import ScalarScalerParams

_OVERFLOW_HISTORY_MAXLEN = 2000


@dataclass
class _RunningMean:
    count: int = 0
    total: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        self.total += value

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else float("nan")


@dataclass
class DriftMonitor:
    scaler: ScalarScalerParams

    # 34.1 data monitoring
    event_count: int = 0
    duplicate_event_count: int = 0
    late_event_count: int = 0
    invalid_row_count: int = 0
    agg_id_discontinuity_count: int = 0
    total_candle_count: int = 0
    missing_candle_count: int = 0
    timestamp_lag_ms: _RunningMean = field(default_factory=_RunningMean)

    # 34.2 feature monitoring + 34.3 grid-drift monitoring
    _scalar_mean: dict = field(default_factory=dict)
    _scalar_clip_hit_count: dict = field(default_factory=dict)
    overflow_candle_count: int = 0
    overflow_fraction_mean: _RunningMean = field(default_factory=_RunningMean)
    lower_overflow_mean: _RunningMean = field(default_factory=_RunningMean)
    upper_overflow_mean: _RunningMean = field(default_factory=_RunningMean)
    _overflow_fraction_history: deque = field(
        default_factory=lambda: deque(maxlen=_OVERFLOW_HISTORY_MAXLEN))

    # 34.4 prediction monitoring
    p_up_mean: _RunningMean = field(default_factory=_RunningMean)
    p_down_mean: _RunningMean = field(default_factory=_RunningMean)
    p_neutral_mean: _RunningMean = field(default_factory=_RunningMean)
    entropy_mean: _RunningMean = field(default_factory=_RunningMean)
    signal_count: int = 0
    trade_taken_count: int = 0
    long_count: int = 0
    short_count: int = 0

    def __post_init__(self) -> None:
        for name in self.scaler.feature_names:
            self._scalar_mean[name] = _RunningMean()
            self._scalar_clip_hit_count[name] = 0

    def record_event(self, *, is_duplicate: bool, is_late: bool, is_invalid: bool,
                      agg_id_gap: bool, event_time_ms: int, ingest_wallclock_ms: int) -> None:
        self.event_count += 1
        if is_duplicate:
            self.duplicate_event_count += 1
        if is_late:
            self.late_event_count += 1
        if is_invalid:
            self.invalid_row_count += 1
        if agg_id_gap:
            self.agg_id_discontinuity_count += 1
        self.timestamp_lag_ms.update(max(0, ingest_wallclock_ms - event_time_ms))

    def record_candle(self, *, is_valid: bool, raw_scalars: dict | None = None,
                       lower_overflow_fraction: float | None = None,
                       upper_overflow_fraction: float | None = None) -> None:
        self.total_candle_count += 1
        if not is_valid:
            self.missing_candle_count += 1
            return

        for name, value in (raw_scalars or {}).items():
            if name not in self._scalar_mean or not np.isfinite(value):
                continue
            self._scalar_mean[name].update(value)
            scaled = (value - self.scaler.center[name]) / self.scaler.scale[name]
            if scaled <= self.scaler.clip_min or scaled >= self.scaler.clip_max:
                self._scalar_clip_hit_count[name] += 1

        if lower_overflow_fraction is not None and upper_overflow_fraction is not None:
            total_overflow = lower_overflow_fraction + upper_overflow_fraction
            if total_overflow > 0:
                self.overflow_candle_count += 1
            self.overflow_fraction_mean.update(total_overflow)
            self.lower_overflow_mean.update(lower_overflow_fraction)
            self.upper_overflow_mean.update(upper_overflow_fraction)
            self._overflow_fraction_history.append(total_overflow)

    def record_prediction(self, *, p_up: float, p_down: float, p_neutral: float,
                           direction: str) -> None:
        self.p_up_mean.update(p_up)
        self.p_down_mean.update(p_down)
        self.p_neutral_mean.update(p_neutral)
        probs = np.array([p_up, p_down, p_neutral])
        probs = probs[probs > 0]
        entropy = float(-(probs * np.log(probs)).sum()) if len(probs) else 0.0
        self.entropy_mean.update(entropy)
        self.signal_count += 1
        if direction in ("long", "short"):
            self.trade_taken_count += 1
            if direction == "long":
                self.long_count += 1
            else:
                self.short_count += 1

    def snapshot(self) -> dict:
        n_events = self.event_count or 1
        n_candles = self.total_candle_count or 1
        overflow_p95 = (float(np.percentile(self._overflow_fraction_history, 95))
                        if self._overflow_fraction_history else float("nan"))
        return {
            "data": {
                "event_count": self.event_count,
                "duplicate_rate": self.duplicate_event_count / n_events,
                "late_event_rate": self.late_event_count / n_events,
                "invalid_row_rate": self.invalid_row_count / n_events,
                "agg_id_discontinuity_count": self.agg_id_discontinuity_count,
                "total_candle_count": self.total_candle_count,
                "missing_candle_rate": self.missing_candle_count / n_candles,
                "mean_timestamp_lag_ms": self.timestamp_lag_ms.mean,
            },
            "features": {
                name: {
                    "live_mean": rm.mean,
                    "training_center": self.scaler.center[name],
                    "training_scale": self.scaler.scale[name],
                    "clip_hit_rate": (self._scalar_clip_hit_count[name] / rm.count
                                      if rm.count else float("nan")),
                }
                for name, rm in self._scalar_mean.items()
            },
            "grid_drift": {
                "overflow_candle_fraction": self.overflow_candle_count / n_candles,
                "mean_overflow_fraction": self.overflow_fraction_mean.mean,
                "p95_overflow_fraction": overflow_p95,
                "mean_lower_overflow_fraction": self.lower_overflow_mean.mean,
                "mean_upper_overflow_fraction": self.upper_overflow_mean.mean,
                "overflow_asymmetry": (self.upper_overflow_mean.mean - self.lower_overflow_mean.mean),
            },
            "predictions": {
                "mean_p_up": self.p_up_mean.mean,
                "mean_p_down": self.p_down_mean.mean,
                "mean_p_neutral": self.p_neutral_mean.mean,
                "mean_entropy": self.entropy_mean.mean,
                "signal_count": self.signal_count,
                "fraction_signals_traded": (self.trade_taken_count / self.signal_count
                                             if self.signal_count else float("nan")),
                "long_count": self.long_count, "short_count": self.short_count,
                "long_short_imbalance": ((self.long_count - self.short_count) / self.trade_taken_count
                                         if self.trade_taken_count else float("nan")),
            },
        }
