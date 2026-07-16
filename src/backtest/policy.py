"""Probability-to-trade EV policy (systemplan.txt component 16b; section 25).

U_t/L_t (barrier distances) and the NEUTRAL-outcome return estimates are all frozen
properties of the label artifact that defined the model's training target - computed once
from inner_calibration's already-stored label fields, never re-derived per cost/latency
scenario. Only minimum_ev_bps is fit per run, and it is fit strictly on inner_calibration
(FR-D) using a grid search that reuses those same stored label fields (via
src.backtest.execution_simulator's shared fill-formula helpers) rather than rescanning raw
trades - policy fitting does not vary by latency scenario (only by cost scenario, through the
EV formula's cost term and the fill-formula costs), so no raw trade data is needed at all for
this step.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.backtest.execution_simulator import (
    DIRECTION_LONG,
    DIRECTION_SHORT,
    compute_funding_cost_bps,
    enforce_one_position_at_a_time,
    fill_prices_and_gross_return,
    raw_exit_price_from_label_fields,
)
from src.labels.triple_barrier import LABEL_NEUTRAL

DIRECTION_NONE = "none"


class InsufficientNeutralSamplesError(RuntimeError):
    """inner_calibration has zero valid NEUTRAL-labeled rows - the neutral return estimates
    (25.2) are undefined without at least one observation."""


@dataclass(frozen=True)
class NeutralReturnEstimates:
    neutral_long_return_bps: float
    neutral_short_return_bps: float
    n_neutral_samples: int


def compute_neutral_return_estimates(
    label_valid: np.ndarray, label: np.ndarray, return_at_time_barrier_bps: np.ndarray,
) -> NeutralReturnEstimates:
    """25.2: "average long/short return of validation NEUTRAL outcomes" - validation means
    inner_calibration in this project's FR-D terminology. A short position over the same NEUTRAL
    price path earns exactly the negation of the long return (same entry/exit prices, opposite
    direction), so both estimates come from the same stored field."""
    mask = label_valid & (label == LABEL_NEUTRAL) & np.isfinite(return_at_time_barrier_bps)
    if not mask.any():
        raise InsufficientNeutralSamplesError(
            "no valid NEUTRAL-labeled inner_calibration samples - cannot estimate neutral_long/"
            "short_return (25.2)"
        )
    long_returns = return_at_time_barrier_bps[mask]
    return NeutralReturnEstimates(
        neutral_long_return_bps=float(long_returns.mean()),
        neutral_short_return_bps=float(-long_returns.mean()),
        n_neutral_samples=int(mask.sum()),
    )


def compute_barrier_distances_bps(entry_reference_price: np.ndarray, upper_price: np.ndarray,
                                   lower_price: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """U_t, L_t (25.2) in bps, from the label artifact's own stored barrier levels - fixed
    target-definition properties, never re-derived per scenario."""
    u_bps = 10000.0 * np.log(upper_price / entry_reference_price)
    l_bps = 10000.0 * np.log(entry_reference_price / lower_price)
    return u_bps, l_bps


def compute_ev_bps(p_up: np.ndarray, p_down: np.ndarray, p_neutral: np.ndarray,
                    u_bps: np.ndarray, l_bps: np.ndarray, neutral: NeutralReturnEstimates,
                    round_trip_cost_bps: float) -> tuple[np.ndarray, np.ndarray]:
    """25.2's EV_long/EV_short, vectorized."""
    ev_long = (p_up * u_bps - p_down * l_bps + p_neutral * neutral.neutral_long_return_bps
               - round_trip_cost_bps)
    ev_short = (p_down * l_bps - p_up * u_bps + p_neutral * neutral.neutral_short_return_bps
                - round_trip_cost_bps)
    return ev_long, ev_short


def decide_directions(ev_long: np.ndarray, ev_short: np.ndarray, minimum_ev_bps: float) -> list[str]:
    """25.3's initial policy."""
    n = len(ev_long)
    directions = [DIRECTION_NONE] * n
    for i in range(n):
        if ev_long[i] > minimum_ev_bps and ev_long[i] > ev_short[i]:
            directions[i] = DIRECTION_LONG
        elif ev_short[i] > minimum_ev_bps and ev_short[i] > ev_long[i]:
            directions[i] = DIRECTION_SHORT
    return directions


def _net_bps_from_label_fields(
    directions: list[str], label_valid: np.ndarray, label: np.ndarray,
    entry_reference_price: np.ndarray, mfe_bps: np.ndarray, mae_bps: np.ndarray,
    return_at_time_barrier_bps: np.ndarray, entry_reference_time_ms: np.ndarray,
    label_end_time_ms: np.ndarray, cost_values: dict, funding_table,
) -> np.ndarray:
    """Net bps per row for whichever rows have directions[i] != "none" AND survive the
    one-position-at-a-time chronological admission rule (24.1), reusing the already-computed
    label fields (no raw-trade rescan - see module docstring). Rows that a candidate signal
    would have wanted to trade but that arrive while a previously-admitted position is still
    open are left as NaN (untraded) - the SAME admission function used by outer-evaluation
    backtesting (src.backtest.execution_simulator.enforce_one_position_at_a_time), so the
    inner-calibration threshold is scored against the same execution constraint the outer
    evaluation (and eventual live trading) will actually enforce, not an unconstrained
    "take every signal" objective."""
    n = len(directions)
    net_bps = np.full(n, np.nan)
    candidate_idx = np.flatnonzero(
        [directions[i] != DIRECTION_NONE and label_valid[i] for i in range(n)]
    )
    if len(candidate_idx) == 0:
        return net_bps

    candidate_entry = entry_reference_time_ms[candidate_idx]
    candidate_exit = label_end_time_ms[candidate_idx]
    order = np.argsort(candidate_entry)
    keep = enforce_one_position_at_a_time(order, candidate_entry, candidate_exit)
    admitted = candidate_idx[keep]

    for i in admitted:
        raw_exit = raw_exit_price_from_label_fields(
            entry_reference_price[i], label[i], mfe_bps[i], mae_bps[i], return_at_time_barrier_bps[i])
        entry_fill, exit_fill, gross = fill_prices_and_gross_return(
            entry_reference_price[i], raw_exit, directions[i], cost_values)
        f_cost_bps, _provenance = compute_funding_cost_bps(
            int(entry_reference_time_ms[i]), int(label_end_time_ms[i]), directions[i],
            funding_table=funding_table, funding_allowance_bps=cost_values["funding_allowance_bps"])
        net_log_return = gross - cost_values["fee_entry_bps"] / 10000.0 \
            - cost_values["fee_exit_bps"] / 10000.0 - f_cost_bps / 10000.0
        net_bps[i] = net_log_return * 10000.0
    return net_bps


@dataclass(frozen=True)
class EVPolicyParams:
    minimum_ev_bps: float
    neutral_long_return_bps: float
    neutral_short_return_bps: float
    n_neutral_samples: int
    round_trip_cost_bps: float
    threshold_grid_size: int
    selection_criterion: str


def fit_ev_policy(
    p_up: np.ndarray, p_down: np.ndarray, p_neutral: np.ndarray, label_valid: np.ndarray,
    label: np.ndarray, entry_reference_price: np.ndarray, upper_price: np.ndarray,
    lower_price: np.ndarray, mfe_bps: np.ndarray, mae_bps: np.ndarray,
    return_at_time_barrier_bps: np.ndarray, entry_reference_time_ms: np.ndarray,
    label_end_time_ms: np.ndarray, cost_values: dict, funding_table, *,
    grid_size: int = 21,
) -> EVPolicyParams:
    """"minimum_ev must be selected using validation data only" (25.3) - validation ==
    inner_calibration (FR-D). Grid search over candidate thresholds spanning the observed
    EV_long/EV_short distribution, each scored by total net return on inner_calibration
    (reusing stored label fields, not a raw-trade rescan); never touches outer_evaluation."""
    round_trip_cost_bps = (cost_values["fee_entry_bps"] + cost_values["fee_exit_bps"]
                            + cost_values["half_spread_entry_bps"] + cost_values["half_spread_exit_bps"]
                            + cost_values["market_impact_entry_bps"] + cost_values["market_impact_exit_bps"]
                            + cost_values["funding_allowance_bps"])
    neutral = compute_neutral_return_estimates(label_valid, label, return_at_time_barrier_bps)
    u_bps, l_bps = compute_barrier_distances_bps(entry_reference_price, upper_price, lower_price)
    ev_long, ev_short = compute_ev_bps(p_up, p_down, p_neutral, u_bps, l_bps, neutral,
                                        round_trip_cost_bps)

    candidate_evs = np.concatenate([ev_long[np.isfinite(ev_long)], ev_short[np.isfinite(ev_short)]])
    if len(candidate_evs) == 0:
        grid = np.array([0.0])
    else:
        grid = np.linspace(np.percentile(candidate_evs, 5), np.percentile(candidate_evs, 95), grid_size)

    best_threshold = float(grid[0])
    best_total_return = -np.inf
    for threshold in grid:
        directions = decide_directions(ev_long, ev_short, threshold)
        net_bps = _net_bps_from_label_fields(
            directions, label_valid, label, entry_reference_price, mfe_bps, mae_bps,
            return_at_time_barrier_bps, entry_reference_time_ms, label_end_time_ms,
            cost_values, funding_table,
        )
        traded = np.isfinite(net_bps)
        total_return = float(net_bps[traded].sum()) if traded.any() else 0.0
        if total_return > best_total_return:
            best_total_return = total_return
            best_threshold = float(threshold)

    return EVPolicyParams(
        minimum_ev_bps=best_threshold, neutral_long_return_bps=neutral.neutral_long_return_bps,
        neutral_short_return_bps=neutral.neutral_short_return_bps,
        n_neutral_samples=neutral.n_neutral_samples, round_trip_cost_bps=round_trip_cost_bps,
        threshold_grid_size=grid_size, selection_criterion="total_net_return_bps_inner_calibration",
    )
