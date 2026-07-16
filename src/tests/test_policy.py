import numpy as np
import pytest

from src.backtest.execution_simulator import enforce_one_position_at_a_time
from src.backtest.policy import (
    DIRECTION_LONG,
    DIRECTION_NONE,
    DIRECTION_SHORT,
    InsufficientNeutralSamplesError,
    compute_barrier_distances_bps,
    compute_ev_bps,
    compute_neutral_return_estimates,
    decide_directions,
    fit_ev_policy,
)
from src.backtest.policy import enforce_one_position_at_a_time as policy_enforce_one_position_at_a_time
from src.backtest.policy import _net_bps_from_label_fields
from src.labels.triple_barrier import LABEL_DOWN, LABEL_NEUTRAL, LABEL_UP

COST_VALUES = {
    "fee_entry_bps": 2.0, "fee_exit_bps": 2.0,
    "half_spread_entry_bps": 0.5, "half_spread_exit_bps": 0.5,
    "market_impact_entry_bps": 0.5, "market_impact_exit_bps": 0.5,
    "funding_allowance_bps": 1.0,
}


def test_neutral_return_estimates_are_negations_of_each_other():
    label_valid = np.array([True, True, True])
    label = np.array([LABEL_NEUTRAL, LABEL_NEUTRAL, LABEL_UP])
    ret_at_tb = np.array([5.0, -3.0, np.nan])
    est = compute_neutral_return_estimates(label_valid, label, ret_at_tb)
    assert est.neutral_long_return_bps == pytest.approx(1.0)  # mean(5, -3)
    assert est.neutral_short_return_bps == pytest.approx(-1.0)
    assert est.n_neutral_samples == 2


def test_neutral_estimate_raises_when_no_neutral_samples():
    label_valid = np.array([True, True])
    label = np.array([LABEL_UP, LABEL_DOWN])
    ret_at_tb = np.array([np.nan, np.nan])
    with pytest.raises(InsufficientNeutralSamplesError):
        compute_neutral_return_estimates(label_valid, label, ret_at_tb)


def test_barrier_distances_symmetric_case():
    entry = np.array([100.0])
    upper = np.array([100.0 * np.exp(0.01)])   # 100 bps up
    lower = np.array([100.0 * np.exp(-0.01)])  # 100 bps down
    u, l = compute_barrier_distances_bps(entry, upper, lower)
    assert u[0] == pytest.approx(100.0, abs=1e-6)
    assert l[0] == pytest.approx(100.0, abs=1e-6)


def test_decide_directions_picks_higher_ev_side():
    ev_long = np.array([10.0, -5.0, 3.0])
    ev_short = np.array([2.0, 8.0, 3.0])
    directions = decide_directions(ev_long, ev_short, minimum_ev_bps=1.0)
    assert directions[0] == DIRECTION_LONG   # long wins, both exceed threshold
    assert directions[1] == DIRECTION_SHORT  # short wins
    assert directions[2] == DIRECTION_NONE   # tie -> no trade (neither strictly greater)


def test_decide_directions_respects_minimum_threshold():
    ev_long = np.array([0.5])
    ev_short = np.array([0.1])
    directions = decide_directions(ev_long, ev_short, minimum_ev_bps=1.0)
    assert directions[0] == DIRECTION_NONE  # below threshold despite long > short


def test_compute_ev_bps_formula():
    from src.backtest.policy import NeutralReturnEstimates
    neutral = NeutralReturnEstimates(neutral_long_return_bps=2.0, neutral_short_return_bps=-2.0,
                                      n_neutral_samples=10)
    p_up = np.array([0.5])
    p_down = np.array([0.2])
    p_neutral = np.array([0.3])
    u_bps = np.array([100.0])
    l_bps = np.array([80.0])
    ev_long, ev_short = compute_ev_bps(p_up, p_down, p_neutral, u_bps, l_bps, neutral,
                                        round_trip_cost_bps=10.0)
    expected_long = 0.5 * 100.0 - 0.2 * 80.0 + 0.3 * 2.0 - 10.0
    expected_short = 0.2 * 80.0 - 0.5 * 100.0 + 0.3 * (-2.0) - 10.0
    assert ev_long[0] == pytest.approx(expected_long)
    assert ev_short[0] == pytest.approx(expected_short)


def test_fit_ev_policy_never_uses_outer_evaluation_data():
    # fit_ev_policy's signature has no outer_evaluation parameter at all - structural
    # guarantee, but assert it runs correctly on a small synthetic inner_calibration set.
    n = 50
    rng = np.random.default_rng(3)
    label_valid = np.ones(n, dtype=bool)
    label = rng.choice([LABEL_UP, LABEL_DOWN, LABEL_NEUTRAL], size=n)
    entry_price = np.full(n, 100.0)
    upper_price = entry_price * np.exp(0.01)
    lower_price = entry_price * np.exp(-0.01)
    mfe_bps = np.where(label == LABEL_UP, 100.0, 0.0)
    mae_bps = np.where(label == LABEL_DOWN, 100.0, 0.0)
    ret_at_tb = np.where(label == LABEL_NEUTRAL, rng.normal(0, 5, size=n), np.nan)
    entry_time = np.arange(n) * 1_000_000
    end_time = entry_time + 500_000
    p_up = rng.uniform(0, 1, n)
    p_down = rng.uniform(0, 1 - p_up, n)
    p_neutral = 1 - p_up - p_down

    params = fit_ev_policy(
        p_up, p_down, p_neutral, label_valid, label, entry_price, upper_price, lower_price,
        mfe_bps, mae_bps, ret_at_tb, entry_time, end_time, COST_VALUES, funding_table=None,
        grid_size=5,
    )
    assert np.isfinite(params.minimum_ev_bps)
    assert params.n_neutral_samples > 0
    assert params.round_trip_cost_bps == pytest.approx(sum(COST_VALUES.values()))


# ----------------- one-position-at-a-time admission shared with outer-evaluation -------------

def test_policy_uses_the_same_admission_function_object_as_execution_simulator():
    # Not just "equivalent logic" - the literal same function, imported from
    # execution_simulator, so inner-calibration fitting and outer-evaluation backtesting can
    # never drift apart in admission semantics.
    assert policy_enforce_one_position_at_a_time is enforce_one_position_at_a_time


def _overlapping_inner_calibration_fixture():
    # Two candidate signals with the SAME direction whose holding periods overlap: entry 0
    # holds [0, 100); entry 1 enters at 40 (well before entry 0's exit) and holds [40, 140).
    # Only one of them is chronologically admissible under 24.1's one-position-at-a-time rule.
    n = 2
    label_valid = np.ones(n, dtype=bool)
    label = np.array([LABEL_UP, LABEL_UP])
    entry_price = np.array([100.0, 100.0])
    mfe_bps = np.array([50.0, 50.0])
    mae_bps = np.array([0.0, 0.0])
    ret_at_tb = np.array([np.nan, np.nan])
    entry_time = np.array([0, 40])
    end_time = np.array([100, 140])
    directions = [DIRECTION_LONG, DIRECTION_LONG]
    return (directions, label_valid, label, entry_price, mfe_bps, mae_bps, ret_at_tb,
            entry_time, end_time)


def test_net_bps_from_label_fields_excludes_overlapping_signal():
    (directions, label_valid, label, entry_price, mfe_bps, mae_bps, ret_at_tb,
     entry_time, end_time) = _overlapping_inner_calibration_fixture()
    net_bps = _net_bps_from_label_fields(
        directions, label_valid, label, entry_price, mfe_bps, mae_bps, ret_at_tb,
        entry_time, end_time, COST_VALUES, funding_table=None,
    )
    # The first (earlier-entering) signal is admitted; the second, which arrives while the
    # first position is still open, must be excluded from the objective entirely (NaN), not
    # summed as if both trades were simultaneously feasible.
    assert np.isfinite(net_bps[0])
    assert np.isnan(net_bps[1])


def test_fit_ev_policy_does_not_double_count_overlapping_signals(monkeypatch):
    # Regression for the external review finding: fit_ev_policy previously scored every
    # candidate signal independently regardless of overlap, which could fit minimum_ev_bps
    # against an infeasible "trade everything" objective that outer-evaluation (constrained to
    # one position at a time) could never actually realize.
    # Third row is a distant, non-overlapping NEUTRAL sample purely so fit_ev_policy's neutral-
    # return estimate (25.2) has at least one observation - it never becomes a candidate signal
    # (its own EV is engineered below the grid) so it doesn't interfere with the overlap check.
    n = 3
    label_valid = np.ones(n, dtype=bool)
    label = np.array([LABEL_UP, LABEL_UP, LABEL_NEUTRAL])
    entry_price = np.array([100.0, 100.0, 100.0])
    upper_price = entry_price * np.exp(0.01)
    lower_price = entry_price * np.exp(-0.01)
    mfe_bps = np.array([50.0, 50.0, 0.0])
    mae_bps = np.array([0.0, 0.0, 0.0])
    ret_at_tb = np.array([np.nan, np.nan, 0.0])
    entry_time = np.array([0, 40, 1_000_000])
    end_time = np.array([100, 140, 1_000_100])
    # Force the first two candidates into the LONG direction at every grid threshold - synthetic
    # probabilities are irrelevant here, only the admission behavior is under test. The third
    # row is engineered so ev_long == ev_short exactly (all-NEUTRAL, zero neutral-return
    # estimate) - decide_directions requires a STRICT inequality, so it is DIRECTION_NONE at
    # every possible threshold and never becomes a candidate signal.
    p_up = np.array([0.9, 0.9, 0.0])
    p_down = np.array([0.05, 0.05, 0.0])
    p_neutral = np.array([0.05, 0.05, 1.0])

    captured_calls = []
    real_admit = enforce_one_position_at_a_time

    def spy(order, entry_time_ms, exit_time_ms):
        keep = real_admit(order, entry_time_ms, exit_time_ms)
        captured_calls.append(keep.sum())
        return keep

    monkeypatch.setattr("src.backtest.policy.enforce_one_position_at_a_time", spy)

    params = fit_ev_policy(
        p_up, p_down, p_neutral, label_valid, label, entry_price, upper_price, lower_price,
        mfe_bps, mae_bps, ret_at_tb, entry_time, end_time, COST_VALUES, funding_table=None,
        grid_size=5,
    )
    assert np.isfinite(params.minimum_ev_bps)
    # The admission function must actually have been invoked while scoring candidate
    # thresholds (both rows share identical probabilities, so at every grid threshold either
    # both are candidates or neither is - every invocation here sees exactly 2 overlapping
    # candidates), and it must never admit both at once.
    assert len(captured_calls) > 0
    assert all(count == 1 for count in captured_calls)
