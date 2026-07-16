"""Daily reconciliation report (systemplan.txt section 34.5), reusing
src.backtest.metrics.compute_economic_metrics VERBATIM over the day's paper trade ledger - the
same economic-metrics formula Milestone 7's backtester reports, applied to live results instead
of a historical scenario. Execution-quality diagnostics (34.5's "observed entry/exit slippage")
come directly from src.live.position_tracker.ResolvedTrade's own entry_reference_price/
exit_reference_price (the pre-cost prices the barrier scan found) versus entry_fill_price/
exit_fill_price (the post-cost, actually-filled prices) - the difference between the two is
exactly the cost model's assumed effect, made observable per trade rather than only in
aggregate.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.backtest.metrics import compute_economic_metrics
from src.live.position_tracker import ResolvedTrade

MS_PER_DAY = 24 * 3600 * 1000


def append_resolved_trade(ledger_path: Path, trade: ResolvedTrade) -> None:
    """Durable, append-only trade ledger (one JSON line per resolved trade) - the source of
    truth for reconciliation reporting. Kept separate from webapp.backend.app.models.
    PaperTradingState's own (small, bounded, dashboard-only) recent-trades list: a live
    collector can run for a very long time, and this file is the only place the FULL trade
    history is retained, so reconciliation reports remain accurate even after the DB row's
    bounded recent-trades window has rolled a trade off."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a") as f:
        f.write(json.dumps(dataclasses.asdict(trade), sort_keys=True) + "\n")


def load_resolved_trades(ledger_path: Path) -> list[ResolvedTrade]:
    if not ledger_path.exists():
        return []
    trades = []
    with open(ledger_path) as f:
        for line in f:
            line = line.strip()
            if line:
                trades.append(ResolvedTrade(**json.loads(line)))
    return trades


def day_bounds_ms(date_str: str) -> tuple[int, int]:
    """date_str: 'YYYY-MM-DD' (UTC calendar day) -> [start_ms, end_ms) exclusive."""
    import datetime as dt

    start = dt.datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    start_ms = int(start.timestamp() * 1000)
    return start_ms, start_ms + MS_PER_DAY


@dataclass
class ReconciliationReport:
    date: str
    range_start_ms: int
    range_end_ms: int
    economic_metrics: dict
    # None (not NaN, matching EconomicMetrics' own optional-field convention) whenever there
    # are zero trades, or zero funding-crossing trades - NaN is not valid JSON and would break
    # API serialization; None round-trips cleanly.
    entry_slippage_bps_mean: float | None
    exit_slippage_bps_mean: float | None
    funding_cost_bps_mean: float | None
    funding_observed_fraction: float | None
    n_trades: int


def _entry_slippage_bps(entry_reference: np.ndarray, entry_fill: np.ndarray,
                         direction: list[str]) -> np.ndarray:
    """Positive always means the entry fill was worse than the reference price the barrier
    scan actually entered at, for either direction (matching execution_simulator's own
    cost-always-hurts sign convention: entry_fill is reference shifted AGAINST the trader by
    spread/impact)."""
    sign = np.array([1.0 if d == "long" else -1.0 for d in direction])
    return 10000.0 * np.log(entry_fill / entry_reference) * sign


def _exit_slippage_bps(exit_reference: np.ndarray, exit_fill: np.ndarray,
                        direction: list[str]) -> np.ndarray:
    """Same convention as _entry_slippage_bps, but exit_fill is shifted AGAINST the trader in
    the opposite ratio direction (see fill_prices_and_gross_return), so reference/fill swap
    order relative to the entry-side formula."""
    sign = np.array([1.0 if d == "long" else -1.0 for d in direction])
    return 10000.0 * np.log(exit_reference / exit_fill) * sign


def build_daily_reconciliation_report(trades: list[ResolvedTrade], date_str: str) -> ReconciliationReport:
    """trades: every ResolvedTrade whose entry_time_ms falls within the UTC calendar day
    `date_str` - filtering by day is the caller's responsibility (mirrors compute_economic_metrics'
    own "already filtered to executed trades" contract)."""
    range_start_ms, range_end_ms = day_bounds_ms(date_str)
    day_trades = [t for t in trades if range_start_ms <= t.entry_time_ms < range_end_ms]
    n = len(day_trades)

    net_bps = np.array([t.net_bps for t in day_trades], dtype=np.float64)
    direction = [t.direction for t in day_trades]
    holding_time_ms = np.array([t.holding_time_ms for t in day_trades], dtype=np.float64)
    entry_time_ms = np.array([t.entry_time_ms for t in day_trades], dtype=np.int64)

    metrics = compute_economic_metrics(
        net_bps, direction, holding_time_ms, entry_time_ms, range_start_ms, range_end_ms)

    if n == 0:
        return ReconciliationReport(
            date=date_str, range_start_ms=range_start_ms, range_end_ms=range_end_ms,
            economic_metrics=metrics.to_dict(), entry_slippage_bps_mean=None,
            exit_slippage_bps_mean=None, funding_cost_bps_mean=None,
            funding_observed_fraction=None, n_trades=0,
        )

    entry_reference = np.array([t.entry_reference_price for t in day_trades])
    entry_fill = np.array([t.entry_fill_price for t in day_trades])
    exit_reference = np.array([t.exit_reference_price for t in day_trades])
    exit_fill = np.array([t.exit_fill_price for t in day_trades])
    funding_cost_bps = np.array([t.funding_cost_bps for t in day_trades])
    funding_observed = np.array(
        [t.funding_provenance == "historically_observed" for t in day_trades])
    funding_with_crossing = np.array(
        [t.funding_provenance != "no_funding_crossing" for t in day_trades])

    entry_slippage = _entry_slippage_bps(entry_reference, entry_fill, direction)
    exit_slippage = _exit_slippage_bps(exit_reference, exit_fill, direction)

    return ReconciliationReport(
        date=date_str, range_start_ms=range_start_ms, range_end_ms=range_end_ms,
        economic_metrics=metrics.to_dict(),
        entry_slippage_bps_mean=float(np.mean(entry_slippage)),
        exit_slippage_bps_mean=float(np.mean(exit_slippage)),
        funding_cost_bps_mean=float(np.mean(funding_cost_bps)),
        funding_observed_fraction=(float(funding_observed.sum() / funding_with_crossing.sum())
                                   if funding_with_crossing.any() else None),
        n_trades=n,
    )
