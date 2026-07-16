import datetime as dt

import numpy as np
import pytest

from src.live.position_tracker import ResolvedTrade
from src.live.reconciliation import (
    append_resolved_trade,
    build_daily_reconciliation_report,
    day_bounds_ms,
    load_resolved_trades,
)

DATE = "2024-03-15"
DAY_START_MS, DAY_END_MS = day_bounds_ms(DATE)


def _trade(entry_time_ms, direction, net_bps, entry_reference_price, entry_fill_price,
           exit_reference_price, exit_fill_price, funding_cost_bps=0.0,
           funding_provenance="no_funding_crossing"):
    return ResolvedTrade(
        decision_candle_start_ms=entry_time_ms - 1000, decision_time_ms=entry_time_ms - 500,
        direction=direction, entry_time_ms=entry_time_ms, entry_fill_price=entry_fill_price,
        exit_time_ms=entry_time_ms + 60_000, exit_fill_price=exit_fill_price,
        resolved_label=2, holding_time_ms=60_000, net_log_return=net_bps / 10000.0,
        net_bps=net_bps, funding_cost_bps=funding_cost_bps, funding_provenance=funding_provenance,
        entry_reference_price=entry_reference_price, exit_reference_price=exit_reference_price,
    )


def test_day_bounds_ms_is_utc_calendar_day():
    start_ms, end_ms = day_bounds_ms("2024-03-15")
    expected_start = int(dt.datetime(2024, 3, 15, tzinfo=dt.timezone.utc).timestamp() * 1000)
    assert start_ms == expected_start
    assert end_ms - start_ms == 24 * 3600 * 1000


def test_empty_day_reports_zero_trades():
    report = build_daily_reconciliation_report([], DATE)
    assert report.n_trades == 0
    assert report.economic_metrics["n_trades"] == 0
    assert report.entry_slippage_bps_mean is None


def test_filters_to_the_requested_day_only():
    in_day = _trade(DAY_START_MS + 1000, "long", 10.0, 100.0, 100.1, 101.0, 100.9)
    outside_day = _trade(DAY_END_MS + 1000, "long", 5.0, 100.0, 100.1, 101.0, 100.9)
    report = build_daily_reconciliation_report([in_day, outside_day], DATE)
    assert report.n_trades == 1


def test_entry_and_exit_slippage_sign_convention_long():
    # Long: entry_fill worse (higher) than entry_reference; exit_fill worse (lower) than
    # exit_reference - both should report POSITIVE slippage (cost hurt the trade).
    trade = _trade(DAY_START_MS + 1000, "long", -5.0,
                    entry_reference_price=100.0, entry_fill_price=100.2,
                    exit_reference_price=101.0, exit_fill_price=100.8)
    report = build_daily_reconciliation_report([trade], DATE)
    assert report.entry_slippage_bps_mean > 0
    assert report.exit_slippage_bps_mean > 0


def test_entry_and_exit_slippage_sign_convention_short():
    # Short: entry_fill worse (lower) than entry_reference; exit_fill worse (higher) than
    # exit_reference - both should still report POSITIVE slippage.
    trade = _trade(DAY_START_MS + 1000, "short", -5.0,
                    entry_reference_price=100.0, entry_fill_price=99.8,
                    exit_reference_price=99.0, exit_fill_price=99.2)
    report = build_daily_reconciliation_report([trade], DATE)
    assert report.entry_slippage_bps_mean > 0
    assert report.exit_slippage_bps_mean > 0


def test_funding_provenance_fraction_excludes_no_crossing_trades():
    observed = _trade(DAY_START_MS + 1000, "long", 1.0, 100.0, 100.1, 101.0, 100.9,
                       funding_cost_bps=0.5, funding_provenance="historically_observed")
    allowance = _trade(DAY_START_MS + 2000, "long", 1.0, 100.0, 100.1, 101.0, 100.9,
                        funding_cost_bps=0.5, funding_provenance="configured_conservative_allowance")
    no_crossing = _trade(DAY_START_MS + 3000, "long", 1.0, 100.0, 100.1, 101.0, 100.9,
                          funding_cost_bps=0.0, funding_provenance="no_funding_crossing")
    report = build_daily_reconciliation_report([observed, allowance, no_crossing], DATE)
    assert report.n_trades == 3
    assert report.funding_observed_fraction == pytest.approx(0.5)


def test_ledger_append_and_load_round_trips(tmp_path):
    ledger_path = tmp_path / "trade_ledger.jsonl"
    trade1 = _trade(DAY_START_MS + 1000, "long", 5.0, 100.0, 100.1, 101.0, 100.9)
    trade2 = _trade(DAY_START_MS + 2000, "short", -3.0, 100.0, 99.9, 99.0, 99.1)

    assert load_resolved_trades(ledger_path) == []
    append_resolved_trade(ledger_path, trade1)
    append_resolved_trade(ledger_path, trade2)

    loaded = load_resolved_trades(ledger_path)
    assert loaded == [trade1, trade2]
