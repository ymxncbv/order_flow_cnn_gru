"""HistoricalFundingRateDownloader (systemplan.txt FR-F; Milestone 7).

Binance USD-M futures publishes actual historical funding payments (not a prediction - V1
explicitly excludes "funding-rate prediction", systemplan.txt section 2) via a public,
unauthenticated REST endpoint. This is genuinely historical data, distinct from the
data.binance.vision monthly archives used for aggTrades - funding events occur roughly every
8 hours, so even a multi-year history is a few thousand rows, small enough to hold entirely
in memory and paginate over a handful of requests.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import requests

FUNDING_RATE_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
MAX_LIMIT = 1000


class FundingDownloadError(RuntimeError):
    """The funding-rate endpoint returned a non-200 response or a malformed payload."""


@dataclass
class RawFundingRow:
    symbol: str
    funding_time_ms: int
    funding_rate: str  # kept as the original decimal string until normalization
    mark_price: str | None


def download_funding_history(
    symbol: str, start_ms: int, end_ms: int, *, session: requests.Session | None = None,
    timeout: float = 15.0, max_requests: int = 50, retry_delay_seconds: float = 1.0,
) -> list[RawFundingRow]:
    """Paginated fetch of every funding event in [start_ms, end_ms). Advances startTime past
    the last returned fundingTime each page; stops when a page returns fewer than MAX_LIMIT
    rows (no more data) or start_ms passes end_ms. Bounded by max_requests as a hard safety
    stop against an unexpected infinite-pagination bug."""
    sess = session or requests
    rows: list[RawFundingRow] = []
    cursor = start_ms
    for _ in range(max_requests):
        if cursor >= end_ms:
            break
        params = {"symbol": symbol, "startTime": cursor, "endTime": end_ms, "limit": MAX_LIMIT}
        response = sess.get(FUNDING_RATE_URL, params=params, timeout=timeout)
        if response.status_code == 429 or response.status_code == 418:
            time.sleep(retry_delay_seconds)
            response = sess.get(FUNDING_RATE_URL, params=params, timeout=timeout)
        if response.status_code != 200:
            raise FundingDownloadError(
                f"funding rate request failed: HTTP {response.status_code} - {response.text[:300]}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise FundingDownloadError(f"funding rate response was not valid JSON: {exc}") from exc
        if not isinstance(payload, list):
            raise FundingDownloadError(f"unexpected funding rate response shape: {type(payload)}")

        page_rows = [
            RawFundingRow(
                symbol=r["symbol"], funding_time_ms=int(r["fundingTime"]),
                funding_rate=str(r["fundingRate"]), mark_price=r.get("markPrice") or None,
            )
            for r in payload
        ]
        rows.extend(page_rows)
        if len(page_rows) < MAX_LIMIT:
            break
        cursor = page_rows[-1].funding_time_ms + 1
    return rows
