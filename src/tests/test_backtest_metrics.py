import numpy as np
import pytest

from src.backtest.metrics import (
    block_bootstrap_cis,
    breakdown_by,
    bucket_by_quantile,
    calendar_quarter,
    calendar_year,
    compute_drawdown_bps,
    compute_economic_metrics,
    compute_equity_curve,
    hour_of_day,
)

DAY_MS = 24 * 3600 * 1000


def test_equity_curve_compounds_log_returns():
    net_bps = np.array([100.0, -50.0, 200.0])  # 1%, -0.5%, 2% approx in log terms
    curve = compute_equity_curve(net_bps)
    expected = np.exp(np.cumsum(net_bps / 10000.0))
    assert np.allclose(curve, expected)
    assert curve[0] == pytest.approx(np.exp(0.01))


def test_drawdown_is_zero_when_monotonically_increasing():
    net_bps = np.array([10.0, 10.0, 10.0])
    curve = compute_equity_curve(net_bps)
    dd = compute_drawdown_bps(curve)
    assert np.all(dd <= 1e-9)


def test_drawdown_captures_a_known_dip():
    # up, up, big down, up - drawdown should be negative right after the big down
    net_bps = np.array([100.0, 100.0, -500.0, 50.0])
    curve = compute_equity_curve(net_bps)
    dd = compute_drawdown_bps(curve)
    assert dd[2] < 0
    assert dd[0] == pytest.approx(0.0, abs=1e-9)


def test_economic_metrics_hand_computed_small_case():
    # 3 trades: +100bps, -50bps, +50bps, over a 10-day span, all "long"
    net_bps = np.array([100.0, -50.0, 50.0])
    direction = ["long", "long", "short"]
    holding = np.array([1000.0, 2000.0, 3000.0])
    entry_time = np.array([0, DAY_MS, 2 * DAY_MS])
    range_start, range_end = 0, 10 * DAY_MS

    m = compute_economic_metrics(net_bps, direction, holding, entry_time, range_start, range_end)
    assert m.n_trades == 3
    assert m.total_net_return_bps == pytest.approx(100.0)
    assert m.average_net_bps_per_trade == pytest.approx(100.0 / 3)
    assert m.median_net_bps_per_trade == pytest.approx(50.0)
    assert m.win_rate == pytest.approx(2 / 3)
    assert m.long_trade_count == 2
    assert m.short_trade_count == 1
    assert m.worst_trade_bps == pytest.approx(-50.0)
    assert m.best_trade_bps == pytest.approx(100.0)
    assert m.consecutive_wins == 1  # no two wins in a row (win, loss, win)
    assert m.consecutive_losses == 1


def test_economic_metrics_empty_trades_returns_zeros_not_crash():
    m = compute_economic_metrics(np.array([]), [], np.array([]), np.array([]), 0, DAY_MS)
    assert m.n_trades == 0
    assert m.total_net_return_bps == 0.0
    assert m.sharpe_ratio is None
    assert m.profit_factor is None


def test_profit_factor_none_when_no_losses():
    net_bps = np.array([10.0, 20.0])
    m = compute_economic_metrics(net_bps, ["long", "long"], np.array([1.0, 1.0]),
                                  np.array([0, 1]), 0, DAY_MS)
    assert m.profit_factor is None  # would be division by zero otherwise


def test_consecutive_streaks_all_wins():
    net_bps = np.array([10.0, 20.0, 30.0])
    m = compute_economic_metrics(net_bps, ["long"] * 3, np.array([1.0] * 3),
                                  np.array([0, 1, 2]), 0, DAY_MS)
    assert m.consecutive_wins == 3
    assert m.consecutive_losses == 0


def test_breakdown_by_splits_correctly():
    net_bps = np.array([10.0, -10.0, 20.0, -20.0])
    direction = ["long", "short", "long", "short"]
    holding = np.array([1.0, 1.0, 1.0, 1.0])
    entry_time = np.array([0, 1, 2, 3])
    groups = np.array(["A", "A", "B", "B"])
    result = breakdown_by(net_bps, direction, holding, entry_time, groups, 0, DAY_MS)
    assert set(result.keys()) == {"A", "B"}
    assert result["A"]["n_trades"] == 2
    assert result["B"]["n_trades"] == 2


def test_bucket_by_quantile_terciles():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    buckets = bucket_by_quantile(values, n_buckets=3)
    assert set(buckets) <= {"q1", "q2", "q3"}
    assert len(buckets) == 9


def test_bucket_by_quantile_handles_nan_as_unknown():
    values = np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0])
    buckets = bucket_by_quantile(values, n_buckets=3)
    assert buckets[1] == "unknown"


def test_hour_of_day_wraps_correctly():
    # 2021-06-01 00:00:00 UTC exactly, plus 90 minutes -> hour 1
    t0 = 1622505600000
    hours = hour_of_day(np.array([t0, t0 + 90 * 60 * 1000]))
    assert hours[0] == 0
    assert hours[1] == 1


def test_calendar_year_and_quarter():
    t = np.array([1622505600000])  # 2021-06-01
    assert calendar_year(t)[0] == 2021
    assert calendar_quarter(t)[0] == "2021Q2"


def test_block_bootstrap_ci_contains_point_estimate_roughly():
    rng = np.random.default_rng(1)
    net_bps = rng.normal(loc=5.0, scale=20.0, size=200)
    result = block_bootstrap_cis(net_bps, n_resamples=200, seed=1)
    assert set(result.keys()) == {"mean_net_return_bps", "profit_factor", "sharpe_ratio", "max_drawdown_bps"}
    mean_ci = result["mean_net_return_bps"]
    assert mean_ci.ci_low < mean_ci.point_estimate < mean_ci.ci_high


def test_block_bootstrap_empty_series_returns_none_fields():
    result = block_bootstrap_cis(np.array([]), n_resamples=50)
    for ci in result.values():
        assert ci.point_estimate is None
        assert ci.ci_low is None
