import math

import numpy as np
import pyarrow as pa
import pytest

from src.labels.triple_barrier import (
    LABEL_DOWN,
    LABEL_INVALID,
    LABEL_NEUTRAL,
    LABEL_UP,
    CostsNotConfiguredError,
    LabelConfig,
    compute_sigma_label,
    label_decision_candles,
    round_trip_cost_bps_from_costs,
)

INTERVAL_MS = 300_000
T0 = 1_622_505_600_000  # decision candle end


def _config(**overrides):
    base = dict(
        horizon_candles=12, barrier_multiplier=1.0, edge_buffer_bps=2.0,
        entry_latency_ms=500, candle_close_grace_ms=1000, maximum_entry_delay_ms=10_000,
        round_trip_cost_bps=12.0, label_volatility_half_life=64.0, interval_ms=INTERVAL_MS,
    )
    base.update(overrides)
    return LabelConfig(**base)


def _run(trades: list[tuple[int, int, float]], sigma=0.001, config=None, coverage_end=None,
         decision_end=T0):
    """trades: list of (time_ms, agg_trade_id, price), pre-sorted."""
    t = np.array([x[0] for x in trades], dtype=np.int64)
    i = np.array([x[1] for x in trades], dtype=np.int64)
    p = np.array([x[2] for x in trades], dtype=np.float64)
    cfg = config or _config()
    horizon_ms = cfg.horizon_candles * cfg.interval_ms
    cov = coverage_end if coverage_end is not None else decision_end + 2 * horizon_ms
    return label_decision_candles(
        np.array([decision_end], dtype=np.int64), np.array([sigma]), t, i, p, cfg, cov,
    ), cfg


# With sigma=0.001, H=12: vol barrier = 10000*1.0*0.001*sqrt(12) = 34.64bps > min 14bps.
# entry_search = T0 + 1500. Entry price 100.0 -> upper ~ 100*exp(0.003464) ~ 100.347,
# lower ~ 99.654.

ENTRY = (T0 + 1500, 10, 100.0)


def test_up_barrier_hit():
    result, cfg = _run([
        ENTRY,
        (T0 + 5000, 11, 100.1),
        (T0 + 9000, 12, 100.5),   # crosses upper
        (T0 + 12000, 13, 99.0),   # later down cross must be ignored (scan stopped)
    ])
    assert result.label[0] == LABEL_UP
    assert result.first_hit_agg_trade_id[0] == 12
    assert result.label_end_time_ms[0] == T0 + 9000
    assert result.time_to_hit_ms[0] == (T0 + 9000) - (T0 + 1500)


def test_down_barrier_hit():
    result, _ = _run([
        ENTRY,
        (T0 + 5000, 11, 99.5),  # crosses lower
    ])
    assert result.label[0] == LABEL_DOWN
    assert result.first_hit_agg_trade_id[0] == 11


def test_neutral_at_time_barrier():
    cfg = _config()
    tb = T0 + 1500 + cfg.horizon_candles * INTERVAL_MS
    result, _ = _run([
        ENTRY,
        (T0 + 5000, 11, 100.1),
        (tb + 100, 12, 100.05),  # first record at/after time barrier, no crossing
    ])
    assert result.label[0] == LABEL_NEUTRAL
    assert result.first_hit_time_ms[0] == -1
    assert result.label_end_time_ms[0] == tb + 100
    assert result.return_at_time_barrier_bps[0] == pytest.approx(10000 * math.log(100.05 / 100.0))


def test_time_barrier_record_price_checked_first():
    # Pseudocode 30.5: price checks precede the time check per record - a crossing ON the
    # first at/after-barrier record resolves UP, not NEUTRAL.
    cfg = _config()
    tb = T0 + 1500 + cfg.horizon_candles * INTERVAL_MS
    result, _ = _run([
        ENTRY,
        (tb + 100, 11, 101.0),  # at/after tb AND crossing upper
    ])
    assert result.label[0] == LABEL_UP


def test_same_millisecond_opposite_barriers_resolved_by_id_order():
    ts = T0 + 5000
    result, _ = _run([
        ENTRY,
        (ts, 11, 99.5),    # lower id: DOWN cross
        (ts, 12, 100.5),   # same ms, higher id: UP cross
    ])
    assert result.label[0] == LABEL_DOWN  # id 11 comes first deterministically
    assert result.same_ms_opposite_barrier_count == 1


def test_entry_delay_exceeded_is_invalid():
    result, _ = _run([
        (T0 + 1500 + 10_001, 10, 100.0),  # first trade 1ms past maximum_entry_delay
        (T0 + 20000, 11, 101.0),
    ])
    assert result.label[0] == LABEL_INVALID
    assert result.invalid_reason[0] == "no_entry_within_max_delay"


def test_incomplete_horizon_is_invalid_even_if_barrier_hit_early():
    cfg = _config()
    tb = T0 + 1500 + cfg.horizon_candles * INTERVAL_MS
    result, _ = _run(
        [ENTRY, (T0 + 5000, 11, 100.5)],  # would hit UP early
        coverage_end=tb - 1,               # but coverage ends before the full horizon
    )
    assert result.label[0] == LABEL_INVALID
    assert result.invalid_reason[0] == "incomplete_horizon"


def test_cost_floor_dominates_when_volatility_tiny():
    cfg0 = _config()
    tb = T0 + 1500 + cfg0.horizon_candles * INTERVAL_MS
    result, cfg = _run([ENTRY, (T0 + 5000, 11, 100.0), (tb + 50, 12, 100.0)], sigma=1e-9)
    # vol barrier ~ 0.000035bps; floor = 12 + 2 = 14bps must win
    assert result.label[0] == LABEL_NEUTRAL
    assert result.barrier_bps[0] == pytest.approx(cfg.minimum_barrier_bps)


def test_nan_sigma_is_invalid():
    result, _ = _run([ENTRY], sigma=float("nan"))
    assert result.label[0] == LABEL_INVALID
    assert result.invalid_reason[0] == "sigma_unavailable"


def test_mfe_mae_tracked_until_resolution():
    cfg = _config()
    tb = T0 + 1500 + cfg.horizon_candles * INTERVAL_MS
    result, _ = _run([
        ENTRY,
        (T0 + 5000, 11, 100.2),   # up 20bps-ish
        (T0 + 9000, 12, 99.8),    # down
        (tb + 100, 13, 100.0),
    ])
    assert result.label[0] == LABEL_NEUTRAL
    assert result.max_favorable_excursion_bps[0] == pytest.approx(10000 * math.log(100.2 / 100.0))
    assert result.max_adverse_excursion_bps[0] == pytest.approx(10000 * math.log(100.0 / 99.8))


def test_round_trip_cost_rejects_placeholders():
    with pytest.raises(CostsNotConfiguredError):
        round_trip_cost_bps_from_costs({"fee_entry_bps": "REQUIRED", "fee_exit_bps": 4.0})
    assert round_trip_cost_bps_from_costs({
        "fee_entry_bps": 4.0, "fee_exit_bps": 4.0, "half_spread_entry_bps": 0.5,
        "half_spread_exit_bps": 0.5, "market_impact_entry_bps": 1.0,
        "market_impact_exit_bps": 1.0, "funding_allowance_bps": 1.0,
    }) == pytest.approx(12.0)


def test_exact_coverage_boundary_is_incomplete_horizon():
    # Reviewer-required exact-boundary case: coverage end is EXCLUSIVE, so a time barrier
    # landing exactly on it is incomplete - even though the upper barrier was hit early.
    cfg = _config()
    tb = T0 + 1500 + cfg.horizon_candles * INTERVAL_MS
    result, _ = _run(
        [ENTRY, (T0 + 5000, 11, 100.5)],  # early UP hit
        coverage_end=tb,                    # coverage ends exactly at the time barrier
    )
    assert result.label[0] == LABEL_INVALID
    assert result.invalid_reason[0] == "incomplete_horizon"


def test_precedence_trade_exactly_at_time_barrier_crossing_down():
    cfg = _config()
    tb = T0 + 1500 + cfg.horizon_candles * INTERVAL_MS
    result, _ = _run([
        ENTRY,
        (tb, 11, 99.0),  # exactly AT the barrier timestamp, crossing lower
    ])
    assert result.label[0] == LABEL_DOWN


def test_precedence_first_trade_after_barrier_not_crossing_is_neutral():
    cfg = _config()
    tb = T0 + 1500 + cfg.horizon_candles * INTERVAL_MS
    result, _ = _run([
        ENTRY,
        (tb + 250, 11, 100.05),  # after the barrier, inside the band
    ])
    assert result.label[0] == LABEL_NEUTRAL


def test_mfe_mae_are_never_negative():
    # Path stays strictly below entry: MFE must clamp to 0, not go negative.
    cfg = _config()
    tb = T0 + 1500 + cfg.horizon_candles * INTERVAL_MS
    result, _ = _run([
        ENTRY,
        (T0 + 5000, 11, 99.9),
        (tb + 100, 12, 99.85),
    ])
    assert result.label[0] == LABEL_NEUTRAL
    assert result.max_favorable_excursion_bps[0] == 0.0
    assert result.max_adverse_excursion_bps[0] > 0


def test_cost_values_must_be_finite_nonnegative_nonbool():
    base = {"fee_entry_bps": 4.0, "fee_exit_bps": 4.0, "half_spread_entry_bps": 0.5,
            "half_spread_exit_bps": 0.5, "market_impact_entry_bps": 1.0,
            "market_impact_exit_bps": 1.0, "funding_allowance_bps": 1.0}
    for bad_value in (float("nan"), float("inf"), -1.0, True):
        with pytest.raises(CostsNotConfiguredError):
            round_trip_cost_bps_from_costs({**base, "fee_entry_bps": bad_value})


def test_label_config_rejects_invalid_domains():
    from src.labels.triple_barrier import InvalidLabelConfigError

    def make(**overrides):
        base = dict(horizon_candles=12, barrier_multiplier=1.0, edge_buffer_bps=2.0,
                    entry_latency_ms=500, candle_close_grace_ms=1000,
                    maximum_entry_delay_ms=10_000, round_trip_cost_bps=12.0,
                    label_volatility_half_life=64.0, interval_ms=INTERVAL_MS)
        base.update(overrides)
        return LabelConfig(**base)

    with pytest.raises(InvalidLabelConfigError):
        make(horizon_candles=0)
    with pytest.raises(InvalidLabelConfigError):
        make(barrier_multiplier=-1.0)
    with pytest.raises(InvalidLabelConfigError):
        make(label_volatility_half_life=0)
    with pytest.raises(InvalidLabelConfigError):
        make(round_trip_cost_bps=float("nan"))
    with pytest.raises(InvalidLabelConfigError):
        make(maximum_entry_delay_ms=-1)


def test_sigma_label_is_past_only():
    # A huge return at candle k must not affect sigma at candle k (baseline read before update).
    n = 10
    close = [100.0] * 5 + [200.0] + [200.0] * 4  # big jump at index 5
    table = pa.table({
        "candle_start_ms": pa.array([T0 + k * INTERVAL_MS for k in range(n)], type=pa.int64()),
        "close": pa.array(close, type=pa.float64()),
        "is_valid": pa.array([True] * n, type=pa.bool_()),
    })
    sigma = compute_sigma_label(table, half_life=4.0)
    assert sigma[5] == pytest.approx(0.0)   # jump not yet in baseline at its own candle
    assert sigma[6] > 0.01                   # but visible immediately after


def test_live_sigma_label_step_matches_compute_sigma_label():
    from src.labels.triple_barrier import LiveSigmaLabelState, live_sigma_label_step

    rng = np.random.default_rng(5)
    n = 40
    close = [100.0]
    for _ in range(n - 1):
        close.append(close[-1] * float(np.exp(rng.normal(0, 0.01))))
    table = pa.table({
        "candle_start_ms": pa.array([T0 + k * INTERVAL_MS for k in range(n)], type=pa.int64()),
        "close": pa.array(close, type=pa.float64()),
        "is_valid": pa.array([True] * n, type=pa.bool_()),
    })
    half_life = 6.0
    offline_sigma = compute_sigma_label(table, half_life=half_life)

    state = LiveSigmaLabelState()
    live_sigma = []
    for c in close:
        state, sigma_label = live_sigma_label_step(state, c, half_life)
        live_sigma.append(sigma_label)

    np.testing.assert_allclose(live_sigma, offline_sigma, rtol=1e-9, atol=1e-12)
