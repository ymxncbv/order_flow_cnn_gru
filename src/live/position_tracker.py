"""Milestone 9's live position tracker (systemplan.txt section 24.1: at most one open paper
position at a time, no pyramiding).

Reuses src.backtest.execution_simulator.simulate_trades / src.labels.triple_barrier.
label_decision_candles VERBATIM - the exact same path-aware barrier-scan mechanics Milestone 7's
ExecutionSimulator already uses for scenario backtesting, just called repeatedly (once per new
trade, or on any schedule the collector chooses) against the growing in-memory trade buffer
collected since entry, with `data_coverage_end_ms` advancing each call. A result of
"incomplete_horizon" means "still open, not yet resolved" - not a failure - mirroring exactly
how Milestone 7 calls the same function with a different data_coverage_end_ms per scenario.

The one thing label_decision_candles cannot tell apart on its own: whether
"no_entry_within_max_delay" means "genuinely no trade arrived in time" or merely "the live
buffer hasn't caught up far enough yet to know". This module resolves that ambiguity itself
(see _classify_no_entry) using a deadline computed purely from decision_time_ms and the frozen
label config - never from how much data happens to be in the buffer.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
import pyarrow as pa

from src.backtest.execution_simulator import (
    compute_funding_cost_bps,
    fill_prices_and_gross_return,
    raw_exit_price_from_label_fields,
)
from src.labels.triple_barrier import LABEL_INVALID, LabelConfig, label_decision_candles


class PositionTrackerError(RuntimeError):
    """An already-opened position resolved to a state that should be structurally impossible
    (e.g. sigma unavailable, or an invalid_reason this module doesn't recognize) - indicates a
    bug, never a normal live condition."""


class ResolutionOutcome(Enum):
    STILL_OPEN = auto()
    RESOLVED = auto()
    NO_ENTRY_FOUND = auto()


@dataclass(frozen=True)
class OpenPosition:
    decision_candle_start_ms: int
    decision_time_ms: int
    direction: str          # "long" or "short" (execution_simulator.DIRECTION_LONG/SHORT)
    sigma_label: float


@dataclass(frozen=True)
class ResolvedTrade:
    decision_candle_start_ms: int
    decision_time_ms: int
    direction: str
    entry_time_ms: int
    entry_fill_price: float
    exit_time_ms: int
    exit_fill_price: float
    resolved_label: int
    holding_time_ms: int
    net_log_return: float
    net_bps: float
    funding_cost_bps: float
    funding_provenance: str
    entry_reference_price: float    # pre-cost price the entry record was found at (34.5)
    exit_reference_price: float     # pre-cost resolution price (barrier/time-barrier level)


def _entry_deadline_ms(position: OpenPosition, config: LabelConfig) -> int:
    """The last possible timestamp at which an entry record could still arrive and count -
    fixed the moment the position is opened, independent of how much trade data has arrived so
    far. Only once the buffer's own coverage has advanced strictly past this point can
    "no_entry_within_max_delay" be trusted as a genuine (not premature) conclusion."""
    entry_search_time = (position.decision_time_ms + config.candle_close_grace_ms
                          + config.entry_latency_ms)
    return entry_search_time + config.maximum_entry_delay_ms


class PositionTracker:
    """At most one open position at a time (24.1). `open()` raises if a position is already
    open - the caller (src.live.collector / ev_decision) is responsible for only opening a new
    position once the previous one has resolved."""

    def __init__(self, label_config: LabelConfig, cost_values: dict,
                 funding_table: pa.Table | None):
        self.label_config = label_config
        self.cost_values = cost_values
        self.funding_table = funding_table
        self._open_position: OpenPosition | None = None

    @property
    def has_open_position(self) -> bool:
        return self._open_position is not None

    def open(self, decision_candle_start_ms: int, decision_time_ms: int, direction: str,
              sigma_label: float) -> None:
        if self._open_position is not None:
            raise PositionTrackerError(
                "cannot open a new position while one is already open (24.1: no pyramiding)"
            )
        self._open_position = OpenPosition(
            decision_candle_start_ms=decision_candle_start_ms, decision_time_ms=decision_time_ms,
            direction=direction, sigma_label=sigma_label,
        )

    def try_resolve(
        self, trade_time_ms: np.ndarray, trade_id: np.ndarray, trade_price: np.ndarray,
        data_coverage_end_ms: int,
    ) -> tuple[ResolutionOutcome, ResolvedTrade | None]:
        """trade_* must be sorted by (transact_time_ms, agg_trade_id) and cover everything
        since (at least) this position's decision_time_ms, up to data_coverage_end_ms
        (exclusive). Returns (STILL_OPEN, None), (RESOLVED, trade), or (NO_ENTRY_FOUND, None) -
        the latter two both clear the open position; STILL_OPEN leaves it open for the next
        call."""
        if self._open_position is None:
            raise PositionTrackerError("try_resolve called with no open position")
        position = self._open_position

        scan = label_decision_candles(
            np.array([position.decision_time_ms], dtype=np.int64),
            np.array([position.sigma_label], dtype=np.float64),
            trade_time_ms, trade_id, trade_price, self.label_config, data_coverage_end_ms,
        )

        if scan.label[0] == LABEL_INVALID:
            reason = scan.invalid_reason[0]
            if reason == "incomplete_horizon":
                return ResolutionOutcome.STILL_OPEN, None
            if reason == "no_entry_within_max_delay":
                if data_coverage_end_ms <= _entry_deadline_ms(position, self.label_config):
                    # Buffer hasn't caught up far enough yet to trust this - not a real verdict.
                    return ResolutionOutcome.STILL_OPEN, None
                self._open_position = None
                return ResolutionOutcome.NO_ENTRY_FOUND, None
            raise PositionTrackerError(
                f"position opened at decision_time_ms={position.decision_time_ms} resolved to "
                f"invalid_reason={reason!r} - this should never happen for an already-decided "
                "live position (sigma_label was known at open time)"
            )

        e_price = float(scan.entry_reference_price[0])
        raw_exit_price = raw_exit_price_from_label_fields(
            e_price, int(scan.label[0]), float(scan.max_favorable_excursion_bps[0]),
            float(scan.max_adverse_excursion_bps[0]), float(scan.return_at_time_barrier_bps[0]),
        )
        entry_fill, exit_fill, gross_log_return = fill_prices_and_gross_return(
            e_price, raw_exit_price, position.direction, self.cost_values)
        entry_time = int(scan.entry_reference_time_ms[0])
        exit_time = int(scan.label_end_time_ms[0])
        funding_cost_bps, funding_provenance = compute_funding_cost_bps(
            entry_time, exit_time, position.direction, funding_table=self.funding_table,
            funding_allowance_bps=self.cost_values["funding_allowance_bps"],
        )
        net_log_return = (
            gross_log_return
            - self.cost_values["fee_entry_bps"] / 10000.0
            - self.cost_values["fee_exit_bps"] / 10000.0
            - funding_cost_bps / 10000.0
        )

        self._open_position = None
        trade = ResolvedTrade(
            decision_candle_start_ms=position.decision_candle_start_ms,
            decision_time_ms=position.decision_time_ms, direction=position.direction,
            entry_time_ms=entry_time, entry_fill_price=entry_fill,
            exit_time_ms=exit_time, exit_fill_price=exit_fill,
            resolved_label=int(scan.label[0]), holding_time_ms=exit_time - entry_time,
            net_log_return=net_log_return, net_bps=net_log_return * 10000.0,
            funding_cost_bps=funding_cost_bps, funding_provenance=funding_provenance,
            entry_reference_price=e_price, exit_reference_price=raw_exit_price,
        )
        return ResolutionOutcome.RESOLVED, trade
