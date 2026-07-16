"""Economic metrics, stability breakdowns, and block-bootstrap confidence intervals
(systemplan.txt 27.2-27.4).

All functions here operate on already-EXECUTED trades only (direction != "none", scan
executable) - callers are responsible for that filtering, the same segment-agnostic contract
already used by src.models.metrics.compute_classification_metrics.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MS_PER_YEAR = 365.25 * 24 * 3600 * 1000
MS_PER_DAY = 24 * 3600 * 1000


@dataclass
class EconomicMetrics:
    n_trades: int
    total_net_return_bps: float
    annualized_return_pct: float | None
    max_drawdown_bps: float
    return_over_max_drawdown: float | None
    sharpe_ratio: float | None
    sortino_ratio: float | None
    profit_factor: float | None
    average_net_bps_per_trade: float
    median_net_bps_per_trade: float
    win_rate: float
    long_trade_count: int
    short_trade_count: int
    turnover_per_day: float
    market_exposure: float
    average_holding_time_ms: float
    maximum_holding_time_ms: float
    consecutive_wins: int
    consecutive_losses: int
    worst_trade_bps: float
    best_trade_bps: float

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def compute_equity_curve(net_bps: np.ndarray) -> np.ndarray:
    """Constant-notional (26) equity curve, one point per trade: equity_i =
    exp(cumsum(log_return))."""
    return np.exp(np.cumsum(net_bps / 10000.0))


def compute_drawdown_bps(equity_curve: np.ndarray) -> np.ndarray:
    """Per-point drawdown in bps (<= 0), relative to the running peak."""
    if len(equity_curve) == 0:
        return np.zeros(0)
    running_max = np.maximum.accumulate(equity_curve)
    return 10000.0 * np.log(equity_curve / running_max)


def _max_consecutive(mask: np.ndarray) -> int:
    best = current = 0
    for v in mask:
        current = current + 1 if v else 0
        best = max(best, current)
    return best


def compute_economic_metrics(
    net_bps: np.ndarray, direction: list[str], holding_time_ms: np.ndarray,
    entry_time_ms: np.ndarray, range_start_ms: int, range_end_ms: int,
) -> EconomicMetrics:
    """net_bps/direction/holding_time_ms/entry_time_ms must already be filtered to executed
    trades only, and should be in chronological (entry_time_ms) order for the
    consecutive-win/loss streak count to be meaningful."""
    n = len(net_bps)
    span_ms = max(1, range_end_ms - range_start_ms)

    if n == 0:
        return EconomicMetrics(
            n_trades=0, total_net_return_bps=0.0, annualized_return_pct=None,
            max_drawdown_bps=0.0, return_over_max_drawdown=None, sharpe_ratio=None,
            sortino_ratio=None, profit_factor=None, average_net_bps_per_trade=0.0,
            median_net_bps_per_trade=0.0, win_rate=0.0, long_trade_count=0, short_trade_count=0,
            turnover_per_day=0.0, market_exposure=0.0, average_holding_time_ms=0.0,
            maximum_holding_time_ms=0.0, consecutive_wins=0, consecutive_losses=0,
            worst_trade_bps=0.0, best_trade_bps=0.0,
        )

    order = np.argsort(entry_time_ms)
    net_bps = net_bps[order]
    holding_time_ms = holding_time_ms[order]
    direction = [direction[i] for i in order]

    total_log_return = float(np.sum(net_bps) / 10000.0)
    total_net_return_bps = total_log_return * 10000.0

    annualized_return_pct = None
    if span_ms > 0:
        annualized_return_pct = (np.exp(total_log_return * (MS_PER_YEAR / span_ms)) - 1.0) * 100.0

    equity = compute_equity_curve(net_bps)
    drawdowns = compute_drawdown_bps(equity)
    max_drawdown_bps = float(-drawdowns.min()) if len(drawdowns) else 0.0
    return_over_max_drawdown = (total_net_return_bps / max_drawdown_bps
                                 if max_drawdown_bps > 0 else None)

    log_returns = net_bps / 10000.0
    trades_per_year = n / (span_ms / MS_PER_YEAR) if span_ms > 0 else 0.0
    sharpe_ratio = None
    if n >= 2 and np.std(log_returns) > 0:
        sharpe_ratio = float(np.mean(log_returns) / np.std(log_returns) * np.sqrt(trades_per_year))
    sortino_ratio = None
    downside = log_returns[log_returns < 0]
    if n >= 2 and len(downside) > 0:
        downside_dev = float(np.sqrt(np.mean(downside ** 2)))
        if downside_dev > 0:
            sortino_ratio = float(np.mean(log_returns) / downside_dev * np.sqrt(trades_per_year))

    gains = net_bps[net_bps > 0].sum()
    losses = -net_bps[net_bps < 0].sum()
    profit_factor = float(gains / losses) if losses > 0 else None

    win_mask = net_bps > 0
    loss_mask = net_bps <= 0

    return EconomicMetrics(
        n_trades=n,
        total_net_return_bps=total_net_return_bps,
        annualized_return_pct=annualized_return_pct,
        max_drawdown_bps=max_drawdown_bps,
        return_over_max_drawdown=return_over_max_drawdown,
        sharpe_ratio=sharpe_ratio,
        sortino_ratio=sortino_ratio,
        profit_factor=profit_factor,
        average_net_bps_per_trade=float(np.mean(net_bps)),
        median_net_bps_per_trade=float(np.median(net_bps)),
        win_rate=float(win_mask.mean()),
        long_trade_count=int(sum(1 for d in direction if d == "long")),
        short_trade_count=int(sum(1 for d in direction if d == "short")),
        # turnover: round-trip legs (entry + exit, hence x2) per calendar day of the
        # evaluation window - a clearly-defined, auditable convention (systemplan does not
        # pin an exact formula).
        turnover_per_day=float(n * 2 / (span_ms / MS_PER_DAY)),
        market_exposure=float(np.sum(holding_time_ms) / span_ms),
        average_holding_time_ms=float(np.mean(holding_time_ms)),
        maximum_holding_time_ms=float(np.max(holding_time_ms)),
        consecutive_wins=_max_consecutive(win_mask),
        consecutive_losses=_max_consecutive(loss_mask),
        worst_trade_bps=float(np.min(net_bps)),
        best_trade_bps=float(np.max(net_bps)),
    )


# ------------------------------- stability breakdowns (27.3) -------------------------------

def breakdown_by(net_bps: np.ndarray, direction: list[str], holding_time_ms: np.ndarray,
                  entry_time_ms: np.ndarray, group_labels: np.ndarray | list,
                  range_start_ms: int, range_end_ms: int) -> dict[str, dict]:
    """Generic groupby - computes compute_economic_metrics() independently within each group
    value present in group_labels. Used for every 27.3 axis (fold/year/quarter/long-vs-short/
    volatility regime/volume regime/time-of-day/confidence bucket/barrier-size bucket/cost
    scenario/latency scenario) by passing the appropriate per-trade label array."""
    group_labels = np.asarray(group_labels)
    out: dict[str, dict] = {}
    for value in sorted(set(group_labels.tolist()), key=str):
        mask = group_labels == value
        out[str(value)] = compute_economic_metrics(
            net_bps[mask], [d for d, m in zip(direction, mask) if m], holding_time_ms[mask],
            entry_time_ms[mask], range_start_ms, range_end_ms,
        ).to_dict()
    return out


def bucket_by_quantile(values: np.ndarray, n_buckets: int = 3,
                        labels: list[str] | None = None) -> np.ndarray:
    """Terciles by default (used for volatility/volume regime and confidence/barrier-size
    buckets) - np.nan values fall into their own "unknown" bucket rather than distorting the
    quantile edges."""
    labels = labels or [f"q{i + 1}" for i in range(n_buckets)]
    out = np.full(len(values), "unknown", dtype=object)
    finite = np.isfinite(values)
    if finite.sum() < n_buckets:
        return out
    edges = np.percentile(values[finite], np.linspace(0, 100, n_buckets + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    bucket_idx = np.searchsorted(edges, values, side="right") - 1
    bucket_idx = np.clip(bucket_idx, 0, n_buckets - 1)
    for i in range(len(values)):
        if finite[i]:
            out[i] = labels[bucket_idx[i]]
    return out


def hour_of_day(time_ms: np.ndarray) -> np.ndarray:
    return ((time_ms // (3600 * 1000)) % 24).astype(int)


def calendar_year(time_ms: np.ndarray) -> np.ndarray:
    import datetime as dt
    return np.array([dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).year for t in time_ms])


def calendar_quarter(time_ms: np.ndarray) -> np.ndarray:
    import datetime as dt
    return np.array([
        f"{dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).year}Q"
        f"{(dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).month - 1) // 3 + 1}"
        for t in time_ms
    ])


# ------------------------------- block bootstrap (27.4) -------------------------------------

@dataclass
class BootstrapCI:
    point_estimate: float | None
    ci_low: float | None
    ci_high: float | None
    n_resamples: int
    block_length: int


def _metric_mean_return(net_bps: np.ndarray) -> float:
    return float(np.mean(net_bps)) if len(net_bps) else float("nan")


def _metric_profit_factor(net_bps: np.ndarray) -> float:
    gains = net_bps[net_bps > 0].sum()
    losses = -net_bps[net_bps < 0].sum()
    return float(gains / losses) if losses > 0 else float("nan")


def _metric_sharpe(net_bps: np.ndarray) -> float:
    r = net_bps / 10000.0
    return float(np.mean(r) / np.std(r)) if len(r) >= 2 and np.std(r) > 0 else float("nan")


def _metric_max_drawdown(net_bps: np.ndarray) -> float:
    equity = compute_equity_curve(net_bps)
    dd = compute_drawdown_bps(equity)
    return float(-dd.min()) if len(dd) else float("nan")


_BOOTSTRAP_METRICS = {
    "mean_net_return_bps": _metric_mean_return,
    "profit_factor": _metric_profit_factor,
    "sharpe_ratio": _metric_sharpe,
    "max_drawdown_bps": _metric_max_drawdown,
}


def block_bootstrap_cis(
    net_bps_chronological: np.ndarray, *, n_resamples: int = 500, block_length: int | None = None,
    seed: int = 0, ci_low_pct: float = 2.5, ci_high_pct: float = 97.5,
) -> dict[str, BootstrapCI]:
    """27.4: block bootstrap (not independent-trade bootstrap) over the CHRONOLOGICALLY
    ORDERED trade-return sequence, since even though trades in this simulator never overlap
    in time (one position at a time - 24.1), returns can still be serially correlated by
    market regime. Moving-block resampling: draw blocks of `block_length` consecutive trades
    (wrapping if needed) with replacement until the resampled series matches the original
    length, for each of n_resamples iterations."""
    n = len(net_bps_chronological)
    results: dict[str, BootstrapCI] = {}
    if n == 0:
        return {name: BootstrapCI(None, None, None, n_resamples, 0) for name in _BOOTSTRAP_METRICS}

    block_length = block_length or max(1, int(np.sqrt(n)))
    rng = np.random.default_rng(seed)
    n_blocks_needed = int(np.ceil(n / block_length))

    resampled_metrics: dict[str, list[float]] = {name: [] for name in _BOOTSTRAP_METRICS}
    for _ in range(n_resamples):
        start_indices = rng.integers(0, n, size=n_blocks_needed)
        pieces = [net_bps_chronological[np.arange(s, s + block_length) % n] for s in start_indices]
        resampled = np.concatenate(pieces)[:n]
        for name, fn in _BOOTSTRAP_METRICS.items():
            resampled_metrics[name].append(fn(resampled))

    for name, fn in _BOOTSTRAP_METRICS.items():
        point = fn(net_bps_chronological)
        values = np.array([v for v in resampled_metrics[name] if np.isfinite(v)])
        if len(values) == 0:
            results[name] = BootstrapCI(point if np.isfinite(point) else None, None, None,
                                         n_resamples, block_length)
            continue
        results[name] = BootstrapCI(
            point_estimate=float(point) if np.isfinite(point) else None,
            ci_low=float(np.percentile(values, ci_low_pct)),
            ci_high=float(np.percentile(values, ci_high_pct)),
            n_resamples=n_resamples, block_length=block_length,
        )
    return results
