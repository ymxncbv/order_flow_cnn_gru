"""Milestone 9: PositionTracker must produce, from repeated incremental try_resolve() calls
against a growing trade buffer, the identical final trade a single batch label_decision_candles
call against the complete buffer would produce - the same "same path-aware mechanics, called
again" guarantee Milestone 7's ExecutionSimulator already relies on for scenario backtesting.
"""
import numpy as np
import pytest

from src.backtest.execution_simulator import DIRECTION_LONG
from src.labels.triple_barrier import LABEL_UP, LabelConfig, label_decision_candles
from src.live.position_tracker import PositionTracker, PositionTrackerError, ResolutionOutcome

CONFIG = LabelConfig(
    horizon_candles=4, barrier_multiplier=2.0, edge_buffer_bps=1.0, entry_latency_ms=100,
    candle_close_grace_ms=50, maximum_entry_delay_ms=5000, round_trip_cost_bps=2.0,
    label_volatility_half_life=20, interval_ms=300_000,
)
COST_VALUES = {
    "fee_entry_bps": 1.0, "fee_exit_bps": 1.0, "half_spread_entry_bps": 0.5,
    "half_spread_exit_bps": 0.5, "market_impact_entry_bps": 0.2, "market_impact_exit_bps": 0.2,
    "funding_allowance_bps": 0.0,
}
DECISION_TIME_MS = 10_000_000
SIGMA_LABEL = 0.002  # generous enough to guarantee a barrier hit well within the horizon


def _generate_trade_stream(rng, n=500):
    """A random walk with an upward drift strong enough to reliably hit the UP barrier, with
    timestamps spanning well past the full horizon_ms (4 * 300_000 = 1_200_000ms) - the
    label-time invariant (frozen convention) requires trade data to extend STRICTLY past the
    full theoretical time barrier before ANY resolution (even an early price hit) is trusted,
    so the reference call below needs genuine full-horizon coverage, not just "enough data to
    see the hit"."""
    entry_search_time = DECISION_TIME_MS + CONFIG.candle_close_grace_ms + CONFIG.entry_latency_ms
    times = entry_search_time + np.sort(rng.integers(0, 6000, size=n)).cumsum() + 10
    price = 100.0
    prices = []
    for _ in range(n):
        price *= float(np.exp(rng.normal(0.0006, 0.0003)))
        prices.append(price)
    ids = np.arange(n, dtype=np.int64)
    return times.astype(np.int64), ids, np.array(prices, dtype=np.float64)


def test_incremental_resolution_matches_single_batch_call():
    rng = np.random.default_rng(3)
    trade_time_ms, trade_id, trade_price = _generate_trade_stream(rng)

    full_coverage_end_ms = int(trade_time_ms[-1]) + 1
    reference = label_decision_candles(
        np.array([DECISION_TIME_MS], dtype=np.int64), np.array([SIGMA_LABEL]),
        trade_time_ms, trade_id, trade_price, CONFIG, full_coverage_end_ms,
    )
    assert reference.label[0] == LABEL_UP  # sanity: drift should produce a genuine price hit

    tracker = PositionTracker(CONFIG, COST_VALUES, funding_table=None)
    tracker.open(decision_candle_start_ms=0, decision_time_ms=DECISION_TIME_MS,
                 direction=DIRECTION_LONG, sigma_label=SIGMA_LABEL)

    resolved = None
    outcome = None
    for k in range(1, len(trade_time_ms) + 1):
        prefix_time = trade_time_ms[:k]
        prefix_id = trade_id[:k]
        prefix_price = trade_price[:k]
        coverage_end_ms = int(prefix_time[-1]) + 1
        outcome, resolved = tracker.try_resolve(prefix_time, prefix_id, prefix_price, coverage_end_ms)
        if outcome is not ResolutionOutcome.STILL_OPEN:
            break

    assert outcome is ResolutionOutcome.RESOLVED
    assert not tracker.has_open_position
    assert resolved.resolved_label == int(reference.label[0])
    assert resolved.entry_time_ms == int(reference.entry_reference_time_ms[0])
    assert resolved.entry_fill_price == pytest.approx(resolved.entry_fill_price)
    assert resolved.exit_time_ms == int(reference.label_end_time_ms[0])


def test_still_open_before_horizon_complete():
    rng = np.random.default_rng(4)
    trade_time_ms, trade_id, trade_price = _generate_trade_stream(rng)

    tracker = PositionTracker(CONFIG, COST_VALUES, funding_table=None)
    tracker.open(decision_candle_start_ms=0, decision_time_ms=DECISION_TIME_MS,
                 direction=DIRECTION_LONG, sigma_label=SIGMA_LABEL)

    # A single early trade: far too little data for the horizon to be complete - must stay open,
    # never mistaken for "no entry found".
    outcome, resolved = tracker.try_resolve(
        trade_time_ms[:1], trade_id[:1], trade_price[:1], int(trade_time_ms[0]) + 1)
    assert outcome is ResolutionOutcome.STILL_OPEN
    assert resolved is None
    assert tracker.has_open_position


def test_open_while_already_open_raises():
    tracker = PositionTracker(CONFIG, COST_VALUES, funding_table=None)
    tracker.open(decision_candle_start_ms=0, decision_time_ms=DECISION_TIME_MS,
                 direction=DIRECTION_LONG, sigma_label=SIGMA_LABEL)
    with pytest.raises(PositionTrackerError):
        tracker.open(decision_candle_start_ms=1, decision_time_ms=DECISION_TIME_MS + 1,
                     direction=DIRECTION_LONG, sigma_label=SIGMA_LABEL)


def test_no_entry_found_only_after_deadline_elapsed():
    """No trades arrive at all - must stay STILL_OPEN until the entry deadline has genuinely
    elapsed, only then classify as NO_ENTRY_FOUND (never prematurely, from a merely-small
    buffer)."""
    tracker = PositionTracker(CONFIG, COST_VALUES, funding_table=None)
    tracker.open(decision_candle_start_ms=0, decision_time_ms=DECISION_TIME_MS,
                 direction=DIRECTION_LONG, sigma_label=SIGMA_LABEL)

    empty = np.array([], dtype=np.int64)
    empty_f = np.array([], dtype=np.float64)
    entry_search_time = DECISION_TIME_MS + CONFIG.candle_close_grace_ms + CONFIG.entry_latency_ms
    still_within_deadline = entry_search_time + CONFIG.maximum_entry_delay_ms
    outcome, resolved = tracker.try_resolve(empty, empty, empty_f, still_within_deadline)
    assert outcome is ResolutionOutcome.STILL_OPEN
    assert tracker.has_open_position

    past_deadline = entry_search_time + CONFIG.maximum_entry_delay_ms + 1
    outcome, resolved = tracker.try_resolve(empty, empty, empty_f, past_deadline)
    assert outcome is ResolutionOutcome.NO_ENTRY_FOUND
    assert resolved is None
    assert not tracker.has_open_position
