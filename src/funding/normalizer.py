"""FundingRateNormalizer (systemplan.txt FR-F; Milestone 7): raw Binance funding-rate rows ->
canonical, sorted, deduplicated table.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation

import pyarrow as pa
import pyarrow.compute as pc

from src.funding.downloader import RawFundingRow


class FundingNormalizationError(RuntimeError):
    """A raw funding row could not be normalized (malformed rate/timestamp) - fails closed
    rather than silently dropping or guessing a value for a cost input."""


def normalize_funding_rows(rows: list[RawFundingRow], symbol: str) -> pa.Table:
    if not rows:
        return pa.table({
            "symbol": pa.array([], type=pa.string()),
            "funding_time_ms": pa.array([], type=pa.int64()),
            "funding_rate": pa.array([], type=pa.float64()),
            "mark_price": pa.array([], type=pa.float64()),
        })

    mismatched = [r for r in rows if r.symbol != symbol]
    if mismatched:
        raise FundingNormalizationError(
            f"{len(mismatched)} row(s) carry a symbol other than the requested {symbol!r} "
            f"(first: {mismatched[0].symbol!r})"
        )

    times: list[int] = []
    rates: list[float] = []
    marks: list[float | None] = []
    for r in rows:
        try:
            rate = float(Decimal(r.funding_rate))
        except (InvalidOperation, ValueError) as exc:
            raise FundingNormalizationError(
                f"malformed funding_rate {r.funding_rate!r} at fundingTime={r.funding_time_ms}"
            ) from exc
        times.append(r.funding_time_ms)
        rates.append(rate)
        marks.append(float(r.mark_price) if r.mark_price else None)

    table = pa.table({
        "symbol": pa.array([symbol] * len(rows), type=pa.string()),
        "funding_time_ms": pa.array(times, type=pa.int64()),
        "funding_rate": pa.array(rates, type=pa.float64()),
        "mark_price": pa.array(marks, type=pa.float64()),
    })

    # Sort by funding_time_ms and drop exact-duplicate timestamps (Binance's own paging
    # boundaries can return the same edge row twice across successive requests).
    indices = pc.sort_indices(table, sort_keys=[("funding_time_ms", "ascending")])
    table = table.take(indices)
    funding_times = table.column("funding_time_ms").to_pylist()
    keep = [i for i in range(len(funding_times)) if i == 0 or funding_times[i] != funding_times[i - 1]]
    if len(keep) != len(funding_times):
        table = table.take(pa.array(keep, type=pa.int64()))
    return table
