"""TripleBarrierLabelBuilder core (systemplan.txt section 17 + pseudocode 30.5).

For each valid decision candle t:
    decision_time      = candle_end_ms_t
    entry_search_time  = decision_time + candle_close_grace_ms + entry_latency_ms
    entry record       = first aggregate trade with transact_time_ms >= entry_search_time
                         (invalid if none within maximum_entry_delay_ms)
    sigma_label_t      = sqrt(EWMA of return_cc^2 ending at t-1)   [past-only, section 17.4]
    barrier_bps        = max(10000 * multiplier * sigma_label * sqrt(H), min_barrier_bps)
    upper/lower        = entry_price * exp(+-barrier_bps/10000)
    time_barrier_ms    = entry_reference_time_ms + H * interval_ms
    scan trades after the entry record in (transact_time_ms, agg_trade_id) order:
        price >= upper first -> UP; price <= lower first -> DOWN;
        first record at/after time_barrier -> NEUTRAL
    same-millisecond opposite-barrier crossings resolve by agg_trade_id ascending (17.9),
    and their frequency is counted.

Labels use the actual future trade path, never future candle OHLC (17.8). The scan is
vectorized per decision candle over numpy views of the (time, id, price) arrays - the label
horizon is bounded (grace + latency + entry delay + H candles), so each candle's scan window
is a small slice of the month's trades located via searchsorted, not a full pass.

Sample-validity policy (16.5 "the complete label horizon exists"): a label is invalid unless
trade data coverage extends STRICTLY past its full time barrier (coverage end is exclusive),
even if a barrier was already hit earlier - partial-horizon labels are never trusted.

TIME-BARRIER PRECEDENCE (frozen convention; Milestone 7's ExecutionSimulator MUST use the
identical rule or label and execution semantics diverge): for each record, price barriers are
checked BEFORE the time condition, so the first record at/after time_barrier_ms still
resolves UP/DOWN if its own price crosses; only otherwise does it resolve NEUTRAL.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

# Class encoding per systemplan.txt 16.4: 0 = DOWN, 1 = NEUTRAL, 2 = UP. -1 = invalid label.
LABEL_DOWN = 0
LABEL_NEUTRAL = 1
LABEL_UP = 2
LABEL_INVALID = -1


class CostsNotConfiguredError(RuntimeError):
    """config.costs still contains 'REQUIRED' placeholders - labels cannot be built without
    real cost assumptions (systemplan.txt 17.5: do not hard-code public fees)."""


class InvalidLabelConfigError(RuntimeError):
    """A label-config parameter is out of its valid domain (non-finite, non-positive where
    positivity is required, boolean masquerading as a number, ...)."""


@dataclass(frozen=True)
class LabelConfig:
    horizon_candles: int
    barrier_multiplier: float
    edge_buffer_bps: float
    entry_latency_ms: int
    candle_close_grace_ms: int
    maximum_entry_delay_ms: int
    round_trip_cost_bps: float
    label_volatility_half_life: float
    interval_ms: int

    def __post_init__(self) -> None:
        strictly_positive = {"horizon_candles": self.horizon_candles,
                              "barrier_multiplier": self.barrier_multiplier,
                              "label_volatility_half_life": self.label_volatility_half_life,
                              "interval_ms": self.interval_ms}
        non_negative = {"edge_buffer_bps": self.edge_buffer_bps,
                         "entry_latency_ms": self.entry_latency_ms,
                         "candle_close_grace_ms": self.candle_close_grace_ms,
                         "maximum_entry_delay_ms": self.maximum_entry_delay_ms,
                         "round_trip_cost_bps": self.round_trip_cost_bps}
        for name, value in {**strictly_positive, **non_negative}.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not np.isfinite(value):
                raise InvalidLabelConfigError(f"{name} must be a finite real number, got {value!r}")
        for name, value in strictly_positive.items():
            if value <= 0:
                raise InvalidLabelConfigError(f"{name} must be > 0, got {value!r}")
        for name, value in non_negative.items():
            if value < 0:
                raise InvalidLabelConfigError(f"{name} must be >= 0, got {value!r}")

    @property
    def minimum_barrier_bps(self) -> float:
        return self.round_trip_cost_bps + self.edge_buffer_bps


COST_COMPONENT_KEYS = ["fee_entry_bps", "fee_exit_bps", "half_spread_entry_bps",
                        "half_spread_exit_bps", "market_impact_entry_bps",
                        "market_impact_exit_bps", "funding_allowance_bps"]


def round_trip_cost_bps_from_costs(costs: dict) -> float:
    """systemplan.txt 17.5. Fails loudly on 'REQUIRED' placeholders instead of guessing, and
    rejects non-finite, negative, or boolean values (bool subclasses int in Python, so a
    stray `true` in YAML would otherwise silently count as 1.0bps)."""
    missing = [k for k in COST_COMPONENT_KEYS
               if isinstance(costs.get(k), bool) or not isinstance(costs.get(k), (int, float))]
    if missing:
        raise CostsNotConfiguredError(
            f"cost parameters are not configured (still placeholders or non-numeric): {missing} "
            "- set numeric values in the config's costs section before building labels"
        )
    bad = [k for k in COST_COMPONENT_KEYS
           if not np.isfinite(costs[k]) or costs[k] < 0]
    if bad:
        raise CostsNotConfiguredError(
            f"cost parameters must be finite and >= 0: {[(k, costs[k]) for k in bad]}"
        )
    return float(sum(costs[k] for k in COST_COMPONENT_KEYS))


def compute_barrier_bps_from_sigma(sigma_label: float, config: LabelConfig) -> float:
    """17.3's barrier-size formula, factored out so Milestone 9's live EV decision glue
    (src.live.ev_decision) can compute the SAME barrier_bps a decision candle would get at
    label-build time - directly from sigma_label and config, with no dependence on the actual
    (not-yet-known, at decision time) entry price - and label_decision_candles below calls this
    identical one-line formula, never a second copy of it."""
    vol_barrier_bps = 10000.0 * config.barrier_multiplier * sigma_label * np.sqrt(config.horizon_candles)
    return max(vol_barrier_bps, config.minimum_barrier_bps)


def compute_sigma_label(candles_table: pa.Table, half_life: float) -> np.ndarray:
    """Past-only per-candle volatility over the VALID candle series (17.4), aligned back to
    full-grid positions (NaN where the candle is invalid). Reuses the same EWMA implementation
    as the scalar features (section 5: one implementation, not parallel formulas)."""
    from src.features.scalars import ewma_baseline_and_series

    n = candles_table.num_rows
    is_valid = candles_table.column("is_valid").to_numpy(zero_copy_only=False)
    sigma_full = np.full(n, np.nan, dtype=np.float64)
    valid_idx = np.flatnonzero(is_valid)
    if len(valid_idx) < 2:
        return sigma_full

    close = candles_table.column("close").to_numpy(zero_copy_only=False)[valid_idx]
    return_cc = np.full(len(valid_idx), np.nan, dtype=np.float64)
    return_cc[1:] = np.log(close[1:] / close[:-1])
    return_cc_sq = np.nan_to_num(return_cc ** 2, nan=0.0)
    baseline, _ = ewma_baseline_and_series(return_cc_sq, half_life)
    sigma_full[valid_idx] = np.sqrt(baseline)
    return sigma_full


@dataclass
class LiveSigmaLabelState:
    """Milestone 9's incremental counterpart to compute_sigma_label's per-candle EWMA - kept
    separate from src.live.rolling_feature_state.LiveFeatureState (which tracks the 16 SCALAR
    features' own, generally different, volatility half-lives) since this one specific EWMA
    exists purely to reproduce label_volatility_half_life's sigma_label at decision time."""
    ewma_prev: float = 0.0
    prev_close: float | None = None


def live_sigma_label_step(state: LiveSigmaLabelState, close: float, half_life: float
                           ) -> tuple[LiveSigmaLabelState, float]:
    """Called once per new VALID candle only (an invalid candle contributes no real return_cc
    and must not advance this EWMA, exactly like every other rolling state in this project).
    Returns (new_state, sigma_label_for_this_candle): the second value is the PRE-update
    baseline (this candle's own return_cc is excluded), matching ewma_baseline_and_series's
    baseline[t] = ewma value as of t-1 - the same value compute_sigma_label assigns to decision
    candle t. No special first-candle seeding is needed (unlike volume/count EWMAs elsewhere in
    this package): return_cc_sq[0] is always exactly 0 by construction (compute_sigma_label's
    own nan_to_num), which is also this state's default ewma_prev, so the two seed identically
    without any special-casing."""
    from src.features.scalars import ewma_alpha, ewma_step

    baseline = state.ewma_prev
    sigma_label = float(np.sqrt(baseline))
    if state.prev_close is None:
        return_cc_sq = 0.0
    else:
        return_cc = float(np.log(close / state.prev_close))
        return_cc_sq = return_cc ** 2
    alpha = ewma_alpha(half_life)
    new_ewma = ewma_step(baseline, return_cc_sq, alpha)
    return LiveSigmaLabelState(ewma_prev=new_ewma, prev_close=close), sigma_label


@dataclass
class LabelBatchResult:
    """One row per decision candle passed in, aligned by position."""
    label: np.ndarray                      # int8; LABEL_* or LABEL_INVALID
    invalid_reason: list[str | None]
    entry_reference_price: np.ndarray      # float64, NaN if invalid
    entry_reference_time_ms: np.ndarray    # int64, -1 if invalid
    entry_reference_agg_trade_id: np.ndarray
    barrier_bps: np.ndarray
    upper_price: np.ndarray
    lower_price: np.ndarray
    time_barrier_ms: np.ndarray
    first_hit_time_ms: np.ndarray          # -1 if no barrier hit
    first_hit_agg_trade_id: np.ndarray
    time_to_hit_ms: np.ndarray
    label_end_time_ms: np.ndarray          # resolution time: hit time, or time-barrier record time
    max_favorable_excursion_bps: np.ndarray  # long-side convention: max upside from entry
    max_adverse_excursion_bps: np.ndarray    # long-side convention: max downside from entry
    return_at_time_barrier_bps: np.ndarray   # NaN unless NEUTRAL
    same_ms_opposite_barrier_count: int      # 17.9 diagnostic, summed over the batch


def label_decision_candles(
    decision_candle_end_ms: np.ndarray,
    sigma_label: np.ndarray,
    trade_time_ms: np.ndarray,
    trade_id: np.ndarray,
    trade_price: np.ndarray,
    config: LabelConfig,
    data_coverage_end_ms: int,
) -> LabelBatchResult:
    """trade_* arrays must be sorted by (transact_time_ms, agg_trade_id) - the canonical-view
    ordering contract - and must cover [min(entry_search_time), data_coverage_end_ms).
    data_coverage_end_ms: exclusive end of CONTINUOUS trade coverage; any label whose time
    barrier extends past it is invalid (incomplete horizon)."""
    n = len(decision_candle_end_ms)
    horizon_ms = config.horizon_candles * config.interval_ms

    label = np.full(n, LABEL_INVALID, dtype=np.int8)
    invalid_reason: list[str | None] = [None] * n
    entry_price = np.full(n, np.nan)
    entry_time = np.full(n, -1, dtype=np.int64)
    entry_id = np.full(n, -1, dtype=np.int64)
    barrier_bps_out = np.full(n, np.nan)
    upper_out = np.full(n, np.nan)
    lower_out = np.full(n, np.nan)
    time_barrier_out = np.full(n, -1, dtype=np.int64)
    hit_time = np.full(n, -1, dtype=np.int64)
    hit_id = np.full(n, -1, dtype=np.int64)
    time_to_hit = np.full(n, -1, dtype=np.int64)
    label_end = np.full(n, -1, dtype=np.int64)
    mfe = np.full(n, np.nan)
    mae = np.full(n, np.nan)
    ret_at_tb = np.full(n, np.nan)
    same_ms_conflicts = 0

    entry_search_times = (decision_candle_end_ms
                          + config.candle_close_grace_ms + config.entry_latency_ms)
    entry_indices = np.searchsorted(trade_time_ms, entry_search_times, side="left")

    for i in range(n):
        if not np.isfinite(sigma_label[i]):
            invalid_reason[i] = "sigma_unavailable"
            continue

        e_idx = entry_indices[i]
        if e_idx >= len(trade_time_ms):
            invalid_reason[i] = "no_entry_within_max_delay"
            continue
        e_time = int(trade_time_ms[e_idx])
        if e_time - int(entry_search_times[i]) > config.maximum_entry_delay_ms:
            invalid_reason[i] = "no_entry_within_max_delay"
            continue

        e_price = float(trade_price[e_idx])
        tb_ms = e_time + horizon_ms
        # data_coverage_end_ms is EXCLUSIVE: a horizon ending exactly at it is incomplete too
        # (coverage stops strictly before that timestamp), so the comparison must be >=.
        if tb_ms >= data_coverage_end_ms:
            invalid_reason[i] = "incomplete_horizon"
            continue

        b_bps = compute_barrier_bps_from_sigma(sigma_label[i], config)
        b_log = b_bps / 10000.0
        upper = e_price * np.exp(b_log)
        lower = e_price * np.exp(-b_log)

        # Scan window: strictly after the entry record, through the first record at/after the
        # time barrier (which is the NEUTRAL resolution record per pseudocode 30.5).
        scan_start = e_idx + 1
        tb_idx = int(np.searchsorted(trade_time_ms, tb_ms, side="left"))
        scan_end = min(tb_idx + 1, len(trade_time_ms))  # include the time-barrier record itself
        window_prices = trade_price[scan_start:scan_end]
        window_times = trade_time_ms[scan_start:scan_end]
        window_ids = trade_id[scan_start:scan_end]

        # Per-record check order follows pseudocode 30.5 exactly: price barriers are checked
        # BEFORE the time condition for each record, so the first record at/after the time
        # barrier can itself still resolve UP/DOWN if its price crosses; only if it doesn't
        # does it resolve NEUTRAL. The window therefore includes that record (scan_end above),
        # and no time pre-filter is applied to the barrier masks.
        up_hits = np.flatnonzero(window_prices >= upper)
        down_hits = np.flatnonzero(window_prices <= lower)

        first_up = int(up_hits[0]) if len(up_hits) else -1
        first_down = int(down_hits[0]) if len(down_hits) else -1

        if first_up >= 0 and first_down >= 0 and window_times[first_up] == window_times[first_down]:
            # 17.9: same-millisecond opposite-barrier crossings - agg_trade_id ascending is the
            # deterministic event order (array order already encodes it); count the incident.
            same_ms_conflicts += 1

        if first_up >= 0 and (first_down < 0 or first_up < first_down):
            resolved_label, hit_local = LABEL_UP, first_up
        elif first_down >= 0:
            resolved_label, hit_local = LABEL_DOWN, first_down
        else:
            resolved_label, hit_local = LABEL_NEUTRAL, -1

        if resolved_label == LABEL_NEUTRAL:
            if tb_idx >= len(trade_time_ms):
                invalid_reason[i] = "incomplete_horizon"
                continue
            resolution_local = scan_end - scan_start - 1  # the time-barrier record
            label_end[i] = int(trade_time_ms[tb_idx])
            ret_at_tb[i] = 10000.0 * np.log(trade_price[tb_idx] / e_price)
        else:
            resolution_local = hit_local
            hit_time[i] = int(window_times[hit_local])
            hit_id[i] = int(window_ids[hit_local])
            time_to_hit[i] = hit_time[i] - e_time
            label_end[i] = hit_time[i]

        path = window_prices[:resolution_local + 1]
        if len(path):
            # Conventional excursion terminology: both are non-negative by definition (a path
            # that never rises has zero favorable excursion, not a negative one).
            mfe[i] = max(0.0, 10000.0 * np.log(path.max() / e_price))
            mae[i] = max(0.0, 10000.0 * np.log(e_price / path.min()))
        else:
            mfe[i] = 0.0
            mae[i] = 0.0

        label[i] = resolved_label
        entry_price[i] = e_price
        entry_time[i] = e_time
        entry_id[i] = int(trade_id[e_idx])
        barrier_bps_out[i] = b_bps
        upper_out[i] = upper
        lower_out[i] = lower
        time_barrier_out[i] = tb_ms

    return LabelBatchResult(
        label=label, invalid_reason=invalid_reason,
        entry_reference_price=entry_price, entry_reference_time_ms=entry_time,
        entry_reference_agg_trade_id=entry_id,
        barrier_bps=barrier_bps_out, upper_price=upper_out, lower_price=lower_out,
        time_barrier_ms=time_barrier_out,
        first_hit_time_ms=hit_time, first_hit_agg_trade_id=hit_id, time_to_hit_ms=time_to_hit,
        label_end_time_ms=label_end,
        max_favorable_excursion_bps=mfe, max_adverse_excursion_bps=mae,
        return_at_time_barrier_bps=ret_at_tb,
        same_ms_opposite_barrier_count=same_ms_conflicts,
    )
