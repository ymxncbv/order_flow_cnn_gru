"""LiveCandleAccumulator (systemplan.txt section 33): builds ONE in-progress candle's OHLC/
volume state AND its raw (unnormalized) footprint-bucket accumulation from live aggTrade
messages, reusing the exact same primitives as the offline batch path (section 5's parity rule):
`OpenCandle`/`merge_candle_stats` (src.candles.candle_builder), `compute_relative_bps`
(src.candles.enrichment), `assign_buckets` (src.features.calibration),
`aggressor_sign_from_is_buyer_maker` (src.candles.aggressor). No candle-aggregation or
bucket-assignment formula is written a second time here.

Finalization timing (33.3): a candle interval is only finalized `candle_close_grace_ms` after
its scheduled end, giving late-arriving trades (Binance's own ~100ms same-price/same-side
aggregation window, plus network jitter) a chance to still land in the right candle. A trade
arriving for an interval that has ALREADY been finalized is recorded as a late-event incident
(33.4) and never rewrites a signal already sent.

A complete grid is always produced (systemplan.txt 9.5, same principle the offline
build_candles_from_batches enforces): if a wall-clock interval elapses with zero trades,
maybe_finalize() still emits an invalid, no-data slot for it rather than silently skipping it -
`next_expected_candle_start_ms` advances exactly one interval at a time, never jumping ahead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.candles.aggressor import aggressor_sign_from_is_buyer_maker
from src.candles.candle_builder import DEFAULT_INTERVAL_MS, OpenCandle, merge_candle_stats
from src.candles.enrichment import compute_relative_bps
from src.features.calibration import GridCalibration, assign_buckets


@dataclass(frozen=True)
class RawTrade:
    agg_trade_id: int
    price: float
    quantity: float
    first_trade_id: int
    last_trade_id: int
    transact_time_ms: int
    is_buyer_maker: bool


@dataclass
class FinalizedLiveCandle:
    candle_start_ms: int
    is_valid: bool
    candle: OpenCandle | None          # None iff is_valid is False (no trades this interval)
    buy_grid: np.ndarray | None        # [K] raw quote notional, NOT yet normalized
    sell_grid: np.ndarray | None       # [K]
    lower_overflow: float
    upper_overflow: float


def _stats_for_one_trade(trade: RawTrade, quote_notional: float, sign: int) -> dict:
    """Mirrors src.candles.candle_builder._group_stats for a group of exactly one trade."""
    return {
        "open": trade.price, "close": trade.price, "high": trade.price, "low": trade.price,
        "base_volume": trade.quantity, "quote_volume": quote_notional,
        "buy_quote": quote_notional if sign > 0 else 0.0,
        "sell_quote": quote_notional if sign < 0 else 0.0,
        "count": 1,
    }


class LiveCandleAccumulator:
    def __init__(self, calibration: GridCalibration, next_expected_candle_start_ms: int,
                 interval_ms: int = DEFAULT_INTERVAL_MS):
        self.calibration = calibration
        self.interval_ms = interval_ms
        self.next_expected_candle_start_ms = next_expected_candle_start_ms
        self._open: OpenCandle | None = None
        self._buy_grid: np.ndarray | None = None
        self._sell_grid: np.ndarray | None = None
        self._lower_overflow = 0.0
        self._upper_overflow = 0.0
        self.late_event_count = 0

    def _candle_start_for(self, ts_ms: int) -> int:
        return (ts_ms // self.interval_ms) * self.interval_ms

    def ingest_trade(self, trade: RawTrade) -> None:
        candle_start = self._candle_start_for(trade.transact_time_ms)
        if candle_start < self.next_expected_candle_start_ms:
            # 33.4: this interval has already been finalized (timer-driven, see maybe_finalize)
            # - record the incident, never rewrite a signal already sent.
            self.late_event_count += 1
            return

        quote_notional = trade.price * trade.quantity
        sign = aggressor_sign_from_is_buyer_maker(trade.is_buyer_maker)
        stats = _stats_for_one_trade(trade, quote_notional, sign)

        if self._open is None or self._open.candle_start_ms != candle_start:
            # Either the very first trade, or a trade for a LATER interval than the one
            # currently accumulating (maybe_finalize() hasn't been polled since that boundary
            # yet) - start a fresh accumulator; never merge two different intervals together.
            self._open = OpenCandle(candle_start_ms=candle_start, **stats)
            k = self.calibration.number_of_bins
            self._buy_grid = np.zeros(k, dtype=np.float64)
            self._sell_grid = np.zeros(k, dtype=np.float64)
            self._lower_overflow = 0.0
            self._upper_overflow = 0.0
        else:
            self._open = merge_candle_stats(self._open, stats)

        relative_bps = compute_relative_bps(trade.price, self._open.open)
        bucket, is_lower_of, is_upper_of = assign_buckets(
            np.array([relative_bps]), self.calibration, epsilon=1e-9)
        # Overflow trades are STILL counted at their clipped edge bucket (assign_buckets already
        # clips to [0, K-1]) AND separately tallied as overflow - additive, not exclusive, per
        # build_footprints_from_batches's identical np.add.at(...) + separate overflow accumulation.
        if sign > 0:
            self._buy_grid[bucket[0]] += quote_notional
        else:
            self._sell_grid[bucket[0]] += quote_notional
        if is_lower_of[0]:
            self._lower_overflow += quote_notional
        if is_upper_of[0]:
            self._upper_overflow += quote_notional

    def maybe_finalize(self, now_ms: int, candle_close_grace_ms: int) -> list[FinalizedLiveCandle]:
        """Called periodically (not only on trade arrival) by the collector loop. Returns zero,
        one, or (if the collector was blocked/slow, or a truly empty interval occurred) more
        than one newly-finalized slots, always in chronological order, always advancing
        next_expected_candle_start_ms by exactly one interval per slot."""
        finalized: list[FinalizedLiveCandle] = []
        while now_ms >= self.next_expected_candle_start_ms + self.interval_ms + candle_close_grace_ms:
            cs = self.next_expected_candle_start_ms
            if self._open is not None and self._open.candle_start_ms == cs:
                finalized.append(FinalizedLiveCandle(
                    candle_start_ms=cs, is_valid=True, candle=self._open,
                    buy_grid=self._buy_grid.copy(), sell_grid=self._sell_grid.copy(),
                    lower_overflow=self._lower_overflow, upper_overflow=self._upper_overflow,
                ))
                self._open = None
                self._buy_grid = None
                self._sell_grid = None
                self._lower_overflow = 0.0
                self._upper_overflow = 0.0
            else:
                finalized.append(FinalizedLiveCandle(
                    candle_start_ms=cs, is_valid=False, candle=None,
                    buy_grid=None, sell_grid=None, lower_overflow=0.0, upper_overflow=0.0,
                ))
            self.next_expected_candle_start_ms = cs + self.interval_ms
        return finalized
