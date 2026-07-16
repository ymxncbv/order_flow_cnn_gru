"""REST backfill client for Binance USD-M futures aggTrades (systemplan.txt section 33's
recovery hardening): a public, unauthenticated, read-only market-data endpoint - the same class
of real-network access already used by src.funding.downloader for historical funding rates, and
mirroring its pagination/retry style directly.

Used for two purposes, both in src.live.state_reconstruction:
  - warmup backfill: pull a bounded historical window (time-range paginated) to reconstruct
    LiveFeatureState from scratch, at collector startup or after a long gap.
  - gap backfill: resume from a specific last-seen agg_trade_id (id paginated) after a short
    disconnect, guaranteeing no trade is skipped between the last one processed and the first
    one seen after reconnecting.
"""
from __future__ import annotations

import time

import requests

from src.live.live_candle_builder import RawTrade

AGG_TRADES_URL = "https://fapi.binance.com/fapi/v1/aggTrades"
MAX_LIMIT = 1000


class AggTradeBackfillError(RuntimeError):
    """The aggTrades REST endpoint returned a non-200 response or a malformed payload."""


def _parse_row(r: dict) -> RawTrade:
    return RawTrade(
        agg_trade_id=int(r["a"]), price=float(r["p"]), quantity=float(r["q"]),
        first_trade_id=int(r["f"]), last_trade_id=int(r["l"]),
        transact_time_ms=int(r["T"]), is_buyer_maker=bool(r["m"]),
    )


def _get(session: requests.Session, params: dict, *, timeout: float, retry_delay_seconds: float,
          max_retries: int = 6) -> list[dict]:
    """Real-data verification (Milestone 9) found the original single-retry-then-raise behavior
    genuinely insufficient: a realistic warmup window on a liquid symbol needs hundreds of
    sequential pages, and Binance's real per-IP rate limit (2400 req/min, observed directly)
    can be hit well before that many requests complete even at a modest pace. Retries now back
    off exponentially (honoring a real `Retry-After` header when Binance sends one) instead of
    giving up after one extra attempt."""
    for attempt in range(max_retries + 1):
        response = session.get(AGG_TRADES_URL, params=params, timeout=timeout)
        if response.status_code not in (429, 418):
            break
        if attempt == max_retries:
            break
        retry_after = response.headers.get("Retry-After")
        delay = float(retry_after) if retry_after else retry_delay_seconds * (2 ** attempt)
        time.sleep(delay)
    if response.status_code != 200:
        raise AggTradeBackfillError(
            f"aggTrades request failed: HTTP {response.status_code} - {response.text[:300]}"
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise AggTradeBackfillError(f"aggTrades response was not valid JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise AggTradeBackfillError(f"unexpected aggTrades response shape: {type(payload)}")
    return payload


def fetch_agg_trades_since_id(
    symbol: str, from_id: int, *, session: requests.Session | None = None, timeout: float = 15.0,
    max_requests: int = 200, retry_delay_seconds: float = 1.0, inter_page_delay_seconds: float = 0.05,
) -> list[RawTrade]:
    """Gap/reconnect backfill: every trade with agg_trade_id >= from_id, paginated forward by
    the last returned id + 1 each page, until a short page signals no more data. A small
    inter-page delay self-throttles pagination so a long backfill doesn't approach Binance's
    real per-IP rate limit in the first place, rather than relying solely on reactive 429
    retries."""
    sess = session or requests
    rows: list[RawTrade] = []
    cursor = from_id
    for i in range(max_requests):
        if i > 0:
            time.sleep(inter_page_delay_seconds)
        payload = _get(sess, {"symbol": symbol, "fromId": cursor, "limit": MAX_LIMIT},
                        timeout=timeout, retry_delay_seconds=retry_delay_seconds)
        page = [_parse_row(r) for r in payload]
        rows.extend(page)
        if len(page) < MAX_LIMIT:
            break
        cursor = page[-1].agg_trade_id + 1
    return rows


def fetch_agg_trades_window(
    symbol: str, start_ms: int, end_ms: int, *, session: requests.Session | None = None,
    timeout: float = 15.0, max_requests: int = 1000, retry_delay_seconds: float = 1.0,
    inter_page_delay_seconds: float = 0.05,
) -> list[RawTrade]:
    """Warmup backfill: every trade in [start_ms, end_ms), time-range paginated (no known
    starting agg_trade_id yet - this is what reconstruct_warm_state uses at collector startup
    or after a gap long enough that the last-seen id's neighborhood is no longer useful). See
    fetch_agg_trades_since_id's docstring re: inter_page_delay_seconds."""
    sess = session or requests
    rows: list[RawTrade] = []
    cursor = start_ms
    for i in range(max_requests):
        if cursor >= end_ms:
            break
        if i > 0:
            time.sleep(inter_page_delay_seconds)
        payload = _get(sess, {"symbol": symbol, "startTime": cursor, "endTime": end_ms,
                               "limit": MAX_LIMIT},
                       timeout=timeout, retry_delay_seconds=retry_delay_seconds)
        page = [_parse_row(r) for r in payload]
        rows.extend(page)
        if len(page) < MAX_LIMIT:
            break
        cursor = page[-1].transact_time_ms + 1
    return rows
