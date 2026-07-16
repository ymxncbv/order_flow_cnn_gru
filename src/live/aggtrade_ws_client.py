"""Async WebSocket client for Binance USD-M futures' real-time aggTrade stream (systemplan.txt
section 33) - a public, unauthenticated, read-only market-data feed (the same class of network
access this project already uses for the historical funding-rate and aggTrades REST endpoints).
"""
from __future__ import annotations

import json
from typing import AsyncIterator

import websockets

from src.live.live_candle_builder import RawTrade

# Binance restructured its WebSocket market-stream infrastructure: the legacy base URL
# ("wss://fstream.binance.com/ws" or "/stream") was retired 2026-04-23 in favor of "/market/ws"
# (see Binance's "Important WebSocket Change Notice" for USDS-Futures market streams). Verified
# directly against the real live feed - the legacy path silently accepted a connection but
# delivered no data, while this path streams real trades immediately.
WS_BASE_URL = "wss://fstream.binance.com/market/ws"


class AggTradeStreamError(RuntimeError):
    """The WebSocket connection failed, or a message could not be parsed as an aggTrade event."""


def parse_agg_trade_message(raw: str) -> RawTrade:
    msg = json.loads(raw)
    if msg.get("e") != "aggTrade":
        raise AggTradeStreamError(f"unexpected event type: {msg.get('e')!r}")
    return RawTrade(
        agg_trade_id=int(msg["a"]), price=float(msg["p"]), quantity=float(msg["q"]),
        first_trade_id=int(msg["f"]), last_trade_id=int(msg["l"]),
        transact_time_ms=int(msg["T"]), is_buyer_maker=bool(msg["m"]),
    )


async def stream_agg_trades(symbol: str, *, ping_interval: float = 20.0) -> AsyncIterator[RawTrade]:
    """Yields RawTrade objects for as long as one connection stays open. This is a SINGLE
    connection attempt with no retry of its own - the caller (src.live.collector) owns
    reconnect-with-backoff and must treat the end of this generator (whether by a raised
    exception or a clean close) as a disconnect requiring gap detection + REST backfill before
    resuming, never as "nothing happened while it was down"."""
    url = f"{WS_BASE_URL}/{symbol.lower()}@aggTrade"
    async with websockets.connect(url, ping_interval=ping_interval) as ws:
        async for raw in ws:
            yield parse_agg_trade_message(raw)
