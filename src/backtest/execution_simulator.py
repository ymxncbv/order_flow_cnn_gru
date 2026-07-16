"""ExecutionSimulator (systemplan.txt component 16; sections 24, 17.2, 24.7).

Reuses TripleBarrierLabelBuilder's path-aware barrier scan
(src.labels.triple_barrier.label_decision_candles) to resolve each simulated trade's outcome
under a SCENARIO-SPECIFIC entry latency (17.2) - this is the literal meaning of 24.5's "use
the same path-aware mechanics as labeling": the exact same function, called again with a
different entry_latency_ms. The barrier SIZE (barrier_multiplier * sigma, the cost-floor, and
horizon_candles) is NEVER re-derived per scenario - those are frozen properties of the trained
model's target definition (copied verbatim from the label artifact's config); only entry
timing (latency scenario) and cost application (cost scenario, funding) vary per run.

Funding (24.6, FR-F): Binance USD-M funding settles on a fixed 8-hour UTC schedule
(00:00/08:00/16:00), which are exact multiples of FUNDING_INTERVAL_MS from the Unix epoch.
Whether a specific crossing's cost is "historically observed" (a real ingested rate) or a
"configured conservative allowance" is decided per crossing by whether real data covers it -
never a static flag - so a trade whose holding period straddles the edge of ingested coverage
is still handled correctly, crossing-by-crossing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa

from src.labels.triple_barrier import (
    LABEL_DOWN,
    LABEL_INVALID,
    LABEL_NEUTRAL,
    LABEL_UP,
    LabelConfig,
    label_decision_candles,
)

DIRECTION_LONG = "long"
DIRECTION_SHORT = "short"

FUNDING_INTERVAL_MS = 8 * 60 * 60 * 1000  # Binance USD-M funding cadence: every 8 hours, UTC

PROVENANCE_OBSERVED = "historically_observed"
PROVENANCE_ALLOWANCE = "configured_conservative_allowance"
# A trade whose holding period crosses no funding boundary at all has zero funding cost
# regardless of data availability - labeling that "historically_observed" would be vacuous
# (no funding decision was actually made), and previously inflated the scenario-level
# provenance tag even in a fully funding-absent backtest (caught by this project's own test
# suite). This third value keeps such trades out of the observed-vs-allowance determination.
PROVENANCE_NO_CROSSING = "no_funding_crossing"


def funding_boundaries_crossed(entry_time_ms: int, exit_time_ms: int) -> list[int]:
    """Every funding timestamp t with entry_time_ms < t <= exit_time_ms - "if a position
    crosses a funding timestamp" (24.6). Epoch 0 is itself a funding-schedule boundary
    (00:00 UTC), so boundaries are exact multiples of FUNDING_INTERVAL_MS."""
    if exit_time_ms <= entry_time_ms:
        return []
    first_boundary_index = entry_time_ms // FUNDING_INTERVAL_MS + 1
    last_boundary_index = exit_time_ms // FUNDING_INTERVAL_MS
    return [i * FUNDING_INTERVAL_MS for i in range(first_boundary_index, last_boundary_index + 1)]


def compute_funding_cost_bps(
    entry_time_ms: int, exit_time_ms: int, direction: str, *,
    funding_table: pa.Table | None, funding_allowance_bps: float,
) -> tuple[float, str]:
    """Returns (total_funding_cost_bps, provenance). Sign convention (24.4): the returned cost
    is SUBTRACTED from net log return for both directions, so a positive value always hurts
    the trade. Longs pay when funding_rate > 0 (shorts receive), matching Binance's actual
    mechanics; the conservative allowance always assumes the worst case for the trader
    (a positive cost every crossing), never a favorable one, regardless of direction."""
    boundaries = funding_boundaries_crossed(entry_time_ms, exit_time_ms)
    if not boundaries:
        return 0.0, PROVENANCE_NO_CROSSING

    sign = 1.0 if direction == DIRECTION_LONG else -1.0
    total_cost_bps = 0.0
    any_allowance_used = False
    funding_by_time: dict[int, float] = {}
    if funding_table is not None and funding_table.num_rows > 0:
        funding_by_time = dict(zip(
            funding_table.column("funding_time_ms").to_pylist(),
            funding_table.column("funding_rate").to_pylist(),
        ))

    for boundary_ms in boundaries:
        rate = funding_by_time.get(boundary_ms)
        if rate is not None:
            total_cost_bps += rate * 10000.0 * sign
        else:
            total_cost_bps += funding_allowance_bps  # conservative: always a cost, either direction
            any_allowance_used = True

    provenance = PROVENANCE_ALLOWANCE if any_allowance_used else PROVENANCE_OBSERVED
    return total_cost_bps, provenance


def raw_exit_price_from_label_fields(entry_price: float, label: int, mfe_bps: float,
                                      mae_bps: float, return_at_time_barrier_bps: float) -> float:
    """The barrier-scan's own excursion fields exactly encode the resolution price by
    construction (the first crossing of a threshold is, by definition, the path
    maximum/minimum up to that point - see module docstring), so no separate trade-path
    rescan is needed to recover it. Shared by simulate_trades (rescanned at outer_evaluation)
    and policy threshold-fitting (reused directly from the label artifact's already-computed
    inner_calibration fields, never rescanned - see src.backtest.policy)."""
    if label == LABEL_UP:
        return entry_price * np.exp(mfe_bps / 10000.0)
    if label == LABEL_DOWN:
        return entry_price * np.exp(-mae_bps / 10000.0)
    if label == LABEL_NEUTRAL:
        return entry_price * np.exp(return_at_time_barrier_bps / 10000.0)
    raise ValueError(f"cannot derive an exit price for label={label} (must be UP/DOWN/NEUTRAL)")


def fill_prices_and_gross_return(entry_price: float, raw_exit_price: float, direction: str,
                                  cost_values: dict) -> tuple[float, float, float]:
    """Entry/exit fill formulas (24.2/24.3) and the resulting gross (pre-fee, pre-funding) log
    return (24.4). Returns (entry_fill_price, exit_fill_price, gross_log_return)."""
    if direction == DIRECTION_LONG:
        entry_fill = entry_price * np.exp(
            (cost_values["half_spread_entry_bps"] + cost_values["market_impact_entry_bps"]) / 10000.0)
        exit_fill = raw_exit_price * np.exp(
            -(cost_values["half_spread_exit_bps"] + cost_values["market_impact_exit_bps"]) / 10000.0)
        gross_log_return = np.log(exit_fill / entry_fill)
    elif direction == DIRECTION_SHORT:
        entry_fill = entry_price * np.exp(
            -(cost_values["half_spread_entry_bps"] + cost_values["market_impact_entry_bps"]) / 10000.0)
        exit_fill = raw_exit_price * np.exp(
            (cost_values["half_spread_exit_bps"] + cost_values["market_impact_exit_bps"]) / 10000.0)
        gross_log_return = np.log(entry_fill / exit_fill)
    else:
        raise ValueError(f"direction must be {DIRECTION_LONG!r} or {DIRECTION_SHORT!r}, got {direction!r}")
    return float(entry_fill), float(exit_fill), float(gross_log_return)


def enforce_one_position_at_a_time(order: np.ndarray, entry_time_ms: np.ndarray,
                                    exit_time_ms: np.ndarray) -> np.ndarray:
    """24.1: max one open position at a time, no pyramiding. Shared by inner-calibration
    policy fitting (src.backtest.policy.fit_ev_policy) and outer-evaluation backtesting
    (src.backtest.backtest_runner._build_scenario_report) so both admit candidate trades under
    IDENTICAL chronological semantics - a policy threshold fit against an unconstrained "take
    every signal" objective would not match how outer evaluation (and eventual live execution)
    actually admits trades one at a time.

    `order` is the index array of candidate trades sorted by entry_time_ms ascending, indexing
    into entry_time_ms/exit_time_ms (which must share the same index space as `order`, i.e. the
    same length and positional meaning). Returns a boolean keep-mask in that same index space: a
    candidate is accepted only when its entry time is >= the previously accepted trade's exit
    time."""
    keep = np.zeros(len(order), dtype=bool)
    open_until = -1
    for idx in order:
        if entry_time_ms[idx] < open_until:
            continue
        keep[idx] = True
        open_until = exit_time_ms[idx]
    return keep


@dataclass
class TradeBatchResult:
    decision_candle_start_ms: np.ndarray
    decision_time_ms: np.ndarray
    direction: list[str]
    executable: np.ndarray            # bool - False if the barrier scan itself was invalid
    invalid_reason: list[str | None]
    entry_time_ms: np.ndarray
    entry_fill_price: np.ndarray
    exit_time_ms: np.ndarray
    exit_fill_price: np.ndarray
    resolved_label: np.ndarray
    holding_time_ms: np.ndarray
    net_log_return: np.ndarray
    net_bps: np.ndarray
    funding_cost_bps: np.ndarray
    funding_provenance: list[str] = field(default_factory=list)


def simulate_trades(
    decision_candle_start_ms: np.ndarray, decision_time_ms: np.ndarray, directions: list[str],
    sigma_label: np.ndarray, trade_time_ms: np.ndarray, trade_id: np.ndarray,
    trade_price: np.ndarray, label_config: LabelConfig, data_coverage_end_ms: int,
    cost_values: dict, funding_table: pa.Table | None,
) -> TradeBatchResult:
    """label_config.entry_latency_ms must already be set to the scenario under test; every
    other field must be copied verbatim from the label artifact that defined the model's
    training target (see module docstring). directions[i] in {"long", "short"} for each
    decision_time_ms[i] (candle END, used for entry-search timing exactly like labeling)."""
    n = len(decision_time_ms)
    assert len(directions) == n

    scan = label_decision_candles(decision_time_ms, sigma_label, trade_time_ms, trade_id,
                                   trade_price, label_config, data_coverage_end_ms)

    executable = scan.label != LABEL_INVALID
    entry_fill = np.full(n, np.nan)
    exit_fill = np.full(n, np.nan)
    net_log_return = np.full(n, np.nan)
    net_bps = np.full(n, np.nan)
    funding_cost_bps = np.full(n, np.nan)
    holding_time_ms = np.full(n, -1, dtype=np.int64)
    funding_provenance: list[str] = [None] * n

    for i in range(n):
        if not executable[i]:
            continue
        direction = directions[i]
        e_price = scan.entry_reference_price[i]
        label = scan.label[i]

        raw_exit_price = raw_exit_price_from_label_fields(
            e_price, label, scan.max_favorable_excursion_bps[i],
            scan.max_adverse_excursion_bps[i], scan.return_at_time_barrier_bps[i],
        )
        entry_fill[i], exit_fill[i], gross_log_return = fill_prices_and_gross_return(
            e_price, raw_exit_price, direction, cost_values)

        f_cost_bps, provenance = compute_funding_cost_bps(
            int(scan.entry_reference_time_ms[i]), int(scan.label_end_time_ms[i]), direction,
            funding_table=funding_table, funding_allowance_bps=cost_values["funding_allowance_bps"],
        )
        funding_cost_bps[i] = f_cost_bps
        funding_provenance[i] = provenance

        net_log_return[i] = (
            gross_log_return
            - cost_values["fee_entry_bps"] / 10000.0
            - cost_values["fee_exit_bps"] / 10000.0
            - f_cost_bps / 10000.0
        )
        net_bps[i] = net_log_return[i] * 10000.0
        holding_time_ms[i] = int(scan.label_end_time_ms[i]) - int(scan.entry_reference_time_ms[i])

    return TradeBatchResult(
        decision_candle_start_ms=decision_candle_start_ms,
        decision_time_ms=decision_time_ms,
        direction=list(directions), executable=executable, invalid_reason=scan.invalid_reason,
        entry_time_ms=scan.entry_reference_time_ms, entry_fill_price=entry_fill,
        exit_time_ms=scan.label_end_time_ms, exit_fill_price=exit_fill,
        resolved_label=scan.label, holding_time_ms=holding_time_ms,
        net_log_return=net_log_return, net_bps=net_bps, funding_cost_bps=funding_cost_bps,
        funding_provenance=funding_provenance,
    )
