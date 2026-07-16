import numpy as np
import pyarrow as pa
import pytest

from src.backtest.execution_simulator import (
    DIRECTION_LONG,
    DIRECTION_SHORT,
    FUNDING_INTERVAL_MS,
    PROVENANCE_ALLOWANCE,
    PROVENANCE_NO_CROSSING,
    PROVENANCE_OBSERVED,
    compute_funding_cost_bps,
    enforce_one_position_at_a_time,
    funding_boundaries_crossed,
    simulate_trades,
)
from src.labels.triple_barrier import LABEL_DOWN, LABEL_NEUTRAL, LABEL_UP, LabelConfig

INTERVAL_MS = 300_000
T0 = 1_622_505_600_000  # exact 8h boundary (epoch is itself a funding boundary)

COST_VALUES = {
    "fee_entry_bps": 4.0, "fee_exit_bps": 4.0,
    "half_spread_entry_bps": 1.0, "half_spread_exit_bps": 1.0,
    "market_impact_entry_bps": 0.5, "market_impact_exit_bps": 0.5,
    "funding_allowance_bps": 1.0,
}


def _config(entry_latency_ms=500):
    return LabelConfig(
        horizon_candles=3, barrier_multiplier=1.0, edge_buffer_bps=2.0,
        entry_latency_ms=entry_latency_ms, candle_close_grace_ms=1000,
        maximum_entry_delay_ms=10_000, round_trip_cost_bps=12.0,
        label_volatility_half_life=64.0, interval_ms=INTERVAL_MS,
    )


def _trades(rows):
    times = np.array([r[0] for r in rows], dtype=np.int64)
    ids = np.array([r[1] for r in rows], dtype=np.int64)
    prices = np.array([r[2] for r in rows], dtype=np.float64)
    return times, ids, prices


# ------------------------------- funding boundary math -------------------------------------

def test_funding_boundaries_crossed_none_within_interval():
    assert funding_boundaries_crossed(T0 + 1000, T0 + 2000) == []


def test_funding_boundaries_crossed_single():
    boundary = T0 + FUNDING_INTERVAL_MS
    assert funding_boundaries_crossed(T0 + 1000, boundary + 1000) == [boundary]


def test_funding_boundaries_crossed_multiple():
    b1 = T0 + FUNDING_INTERVAL_MS
    b2 = T0 + 2 * FUNDING_INTERVAL_MS
    assert funding_boundaries_crossed(T0 - 1000, b2 + 1000) == [T0, b1, b2]


def test_funding_cost_uses_observed_rate_when_available():
    boundary = T0 + FUNDING_INTERVAL_MS
    table = pa.table({"funding_time_ms": pa.array([boundary], type=pa.int64()),
                       "funding_rate": pa.array([0.0001], type=pa.float64())})
    cost, provenance = compute_funding_cost_bps(
        T0, boundary + 1000, DIRECTION_LONG, funding_table=table, funding_allowance_bps=5.0)
    assert provenance == PROVENANCE_OBSERVED
    assert cost == pytest.approx(0.0001 * 10000.0)  # long pays positive-rate funding


def test_funding_cost_flips_sign_for_short():
    boundary = T0 + FUNDING_INTERVAL_MS
    table = pa.table({"funding_time_ms": pa.array([boundary], type=pa.int64()),
                       "funding_rate": pa.array([0.0001], type=pa.float64())})
    cost, _ = compute_funding_cost_bps(
        T0, boundary + 1000, DIRECTION_SHORT, funding_table=table, funding_allowance_bps=5.0)
    assert cost == pytest.approx(-0.0001 * 10000.0)  # short receives positive-rate funding


def test_funding_cost_falls_back_to_allowance_when_no_data():
    boundary = T0 + FUNDING_INTERVAL_MS
    cost, provenance = compute_funding_cost_bps(
        T0, boundary + 1000, DIRECTION_LONG, funding_table=None, funding_allowance_bps=5.0)
    assert provenance == PROVENANCE_ALLOWANCE
    assert cost == pytest.approx(5.0)


def test_funding_cost_no_crossing_is_a_distinct_provenance_not_observed():
    # A trade whose holding period never reaches a funding boundary has made no funding
    # decision at all - labeling it "historically_observed" would be vacuous and (as caught
    # by the backtest runner's own tests) would silently inflate the scenario-level
    # provenance tag even when zero real funding data exists.
    cost, provenance = compute_funding_cost_bps(
        T0 + 1000, T0 + 2000, DIRECTION_LONG, funding_table=None, funding_allowance_bps=5.0)
    assert provenance == PROVENANCE_NO_CROSSING
    assert cost == 0.0
    # Also true when real funding data DOES exist but simply isn't crossed by this trade.
    table = pa.table({"funding_time_ms": pa.array([T0 + FUNDING_INTERVAL_MS], type=pa.int64()),
                       "funding_rate": pa.array([0.0001], type=pa.float64())})
    cost, provenance = compute_funding_cost_bps(
        T0 + 1000, T0 + 2000, DIRECTION_LONG, funding_table=table, funding_allowance_bps=5.0)
    assert provenance == PROVENANCE_NO_CROSSING
    assert cost == 0.0


def test_funding_cost_allowance_always_positive_for_both_directions():
    # Conservative: the allowance never favors the trader, regardless of direction.
    boundary = T0 + FUNDING_INTERVAL_MS
    cost_long, _ = compute_funding_cost_bps(T0, boundary + 1, DIRECTION_LONG, funding_table=None,
                                             funding_allowance_bps=3.0)
    cost_short, _ = compute_funding_cost_bps(T0, boundary + 1, DIRECTION_SHORT, funding_table=None,
                                              funding_allowance_bps=3.0)
    assert cost_long == 3.0
    assert cost_short == 3.0


# ------------------------------- simulate_trades --------------------------------------------

def test_long_trade_hitting_upper_barrier_fill_and_return():
    candle_end = T0 + INTERVAL_MS
    entry_search = candle_end + 1000 + 500  # grace + latency
    entry = (entry_search + 10, 1, 100.0)
    # horizon=3 candles -> time_barrier = entry_time + 3*INTERVAL_MS
    up_hit = (entry_search + 20, 2, 101.0)  # crosses a plausible upper barrier
    times, ids, prices = _trades([entry, up_hit])
    sigma = np.array([0.002])  # sigma_label chosen so vol barrier < up_hit's ~100bps move... use small sigma so cost-floor dominates
    config = _config()
    coverage_end = entry_search + 4 * INTERVAL_MS

    result = simulate_trades(
        decision_candle_start_ms=np.array([T0]), decision_time_ms=np.array([candle_end]),
        directions=["long"], sigma_label=sigma, trade_time_ms=times, trade_id=ids,
        trade_price=prices, label_config=config, data_coverage_end_ms=coverage_end,
        cost_values=COST_VALUES, funding_table=None,
    )
    assert result.executable[0]
    assert result.resolved_label[0] == LABEL_UP
    e_price = 100.0
    expected_entry_fill = e_price * np.exp((1.0 + 0.5) / 10000.0)
    assert result.entry_fill_price[0] == pytest.approx(expected_entry_fill)
    # exit fill should be based on the actual crossing trade price (101.0), discounted
    expected_exit_fill = 101.0 * np.exp(-(1.0 + 0.5) / 10000.0)
    assert result.exit_fill_price[0] == pytest.approx(expected_exit_fill, rel=1e-6)
    expected_gross = np.log(expected_exit_fill / expected_entry_fill)
    expected_net_log = expected_gross - 4.0 / 10000.0 - 4.0 / 10000.0
    assert result.net_log_return[0] == pytest.approx(expected_net_log, rel=1e-6)


def test_short_trade_profits_when_price_falls():
    candle_end = T0 + INTERVAL_MS
    entry_search = candle_end + 1000 + 500
    entry = (entry_search + 10, 1, 100.0)
    down_hit = (entry_search + 20, 2, 99.0)
    times, ids, prices = _trades([entry, down_hit])
    sigma = np.array([0.002])
    config = _config()
    coverage_end = entry_search + 4 * INTERVAL_MS

    result = simulate_trades(
        decision_candle_start_ms=np.array([T0]), decision_time_ms=np.array([candle_end]),
        directions=["short"], sigma_label=sigma, trade_time_ms=times, trade_id=ids,
        trade_price=prices, label_config=config, data_coverage_end_ms=coverage_end,
        cost_values=COST_VALUES, funding_table=None,
    )
    assert result.executable[0]
    assert result.resolved_label[0] == LABEL_DOWN
    assert result.net_log_return[0] > 0  # short profits when price falls, net of costs


def test_neutral_trade_uses_time_barrier_price():
    candle_end = T0 + INTERVAL_MS
    entry_search = candle_end + 1000 + 500
    entry = (entry_search + 10, 1, 100.0)
    config = _config(entry_latency_ms=500)
    tb_ms = entry_search + 10 + config.horizon_candles * INTERVAL_MS
    flat_trade = (tb_ms, 2, 100.05)  # stays inside the (large) barrier band
    times, ids, prices = _trades([entry, flat_trade])
    sigma = np.array([0.05])  # large sigma -> wide barrier, won't be hit by a 5bps move
    coverage_end = tb_ms + INTERVAL_MS

    result = simulate_trades(
        decision_candle_start_ms=np.array([T0]), decision_time_ms=np.array([candle_end]),
        directions=["long"], sigma_label=sigma, trade_time_ms=times, trade_id=ids,
        trade_price=prices, label_config=config, data_coverage_end_ms=coverage_end,
        cost_values=COST_VALUES, funding_table=None,
    )
    assert result.executable[0]
    assert result.resolved_label[0] == LABEL_NEUTRAL
    expected_exit_fill = 100.05 * np.exp(-(1.0 + 0.5) / 10000.0)
    assert result.exit_fill_price[0] == pytest.approx(expected_exit_fill, rel=1e-6)


def test_invalid_scan_result_marked_not_executable():
    candle_end = T0 + INTERVAL_MS
    # No trades at all -> entry search finds nothing -> invalid.
    times, ids, prices = _trades([])
    result = simulate_trades(
        decision_candle_start_ms=np.array([T0]), decision_time_ms=np.array([candle_end]),
        directions=["long"], sigma_label=np.array([0.01]), trade_time_ms=times, trade_id=ids,
        trade_price=prices, label_config=_config(), data_coverage_end_ms=candle_end + 10_000_000,
        cost_values=COST_VALUES, funding_table=None,
    )
    assert not result.executable[0]
    assert np.isnan(result.net_log_return[0])


def test_different_latency_scenarios_change_entry_price():
    candle_end = T0 + INTERVAL_MS
    grace = 1000
    # Two trades: an early one (would be picked at low latency) and a later one at a
    # different price (picked at higher latency), plus a trade at/after the time barrier for
    # BOTH scenarios so the scan window has real coverage through resolution (a nominal
    # coverage_end alone is not enough - label_decision_candles requires an actual trade
    # record at/after the time barrier to resolve NEUTRAL and avoid "incomplete_horizon").
    early = (candle_end + grace + 100 + 5, 1, 100.0)
    late = (candle_end + grace + 1000 + 5, 2, 102.0)
    horizon_ms = 3 * INTERVAL_MS
    far_trade = (late[0] + horizon_ms + 1000, 3, 100.5)
    times, ids, prices = _trades([early, late, far_trade])
    sigma = np.array([0.05])
    coverage_end = far_trade[0] + 10 * INTERVAL_MS

    low_latency = simulate_trades(
        decision_candle_start_ms=np.array([T0]), decision_time_ms=np.array([candle_end]),
        directions=["long"], sigma_label=sigma, trade_time_ms=times, trade_id=ids,
        trade_price=prices, label_config=_config(entry_latency_ms=100),
        data_coverage_end_ms=coverage_end, cost_values=COST_VALUES, funding_table=None,
    )
    high_latency = simulate_trades(
        decision_candle_start_ms=np.array([T0]), decision_time_ms=np.array([candle_end]),
        directions=["long"], sigma_label=sigma, trade_time_ms=times, trade_id=ids,
        trade_price=prices, label_config=_config(entry_latency_ms=1000),
        data_coverage_end_ms=coverage_end, cost_values=COST_VALUES, funding_table=None,
    )
    assert low_latency.entry_time_ms[0] != high_latency.entry_time_ms[0]
    assert low_latency.entry_fill_price[0] < high_latency.entry_fill_price[0]


# --------------------------- enforce_one_position_at_a_time (24.1) ---------------------------

def test_enforce_one_position_at_a_time_rejects_overlapping_candidate():
    # Candidate 1 spans [0, 100); candidate 2 enters at 50 (overlaps) and must be rejected;
    # candidate 3 enters at 100 (exactly at the prior exit) and must be admitted (>=, not >).
    entry = np.array([0, 50, 100])
    exit_ = np.array([100, 150, 200])
    order = np.argsort(entry)
    keep = enforce_one_position_at_a_time(order, entry, exit_)
    assert keep.tolist() == [True, False, True]


def test_enforce_one_position_at_a_time_handles_unsorted_input_order():
    # Same three candidates, but `order` is not already chronological - the function must sort
    # by entry_time_ms itself via the supplied order, not assume array position == time order.
    entry = np.array([100, 0, 50])   # candidate indices: 0->100, 1->0, 2->50
    exit_ = np.array([200, 100, 150])
    order = np.argsort(entry)  # chronological traversal: idx 1 (t=0), idx 2 (t=50), idx 0 (t=100)
    keep = enforce_one_position_at_a_time(order, entry, exit_)
    assert keep.tolist() == [True, True, False]  # idx0 kept, idx1 kept, idx2 (t=50) overlaps idx1


def test_enforce_one_position_at_a_time_no_overlaps_keeps_everything():
    entry = np.array([0, 100, 200])
    exit_ = np.array([100, 200, 300])
    order = np.argsort(entry)
    keep = enforce_one_position_at_a_time(order, entry, exit_)
    assert keep.all()
