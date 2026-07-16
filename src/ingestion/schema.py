"""Lossless Bronze schema (FR-A): a 1:1 semantic copy of every Binance aggTrades source row,
plus lineage columns that let every Bronze row be traced back to the exact source archive it
came from. This is what makes deleting the raw ZIP after ingestion safe.

Do not add validation-based filtering here - a row that parses into these types goes to
Bronze unconditionally. Basic sanity checks (price > 0, etc.) and deduplication happen in a
derived canonical view (Milestone 2), never at this layer.
"""
from __future__ import annotations

import pyarrow as pa

# decimal128(38, 10): 10 fractional digits is comfortably more precision than Binance ever
# publishes for BTCUSDT price/quantity, while staying well inside decimal128's 38-digit limit.
PRICE_QUANTITY_DECIMAL = pa.decimal128(38, 10)
DECIMAL_SCALE = 10

PARSER_VERSION = "1"
SCHEMA_VERSION = "binance_futures_um_aggtrades_v1"

# The 7 official Binance futures aggTrades fields, in their documented order (systemplan.txt #4.2).
SOURCE_FIELDS = [
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time_ms",
    "is_buyer_maker",
]

BRONZE_SCHEMA = pa.schema([
    pa.field("agg_trade_id", pa.int64()),
    pa.field("price", PRICE_QUANTITY_DECIMAL),
    pa.field("quantity", PRICE_QUANTITY_DECIMAL),
    pa.field("first_trade_id", pa.int64()),
    pa.field("last_trade_id", pa.int64()),
    pa.field("transact_time_ms", pa.int64()),
    pa.field("is_buyer_maker", pa.bool_()),
    # Lineage (FR-A) - every row traces back to the exact source archive/row it came from.
    pa.field("source_archive_filename", pa.string()),
    pa.field("source_archive_sha256", pa.string()),
    pa.field("source_row_number", pa.int64()),
    pa.field("source_schema_version", pa.string()),
    pa.field("parser_version", pa.string()),
    pa.field("header_was_present", pa.bool_()),
    pa.field("ingestion_time_utc", pa.timestamp("us")),
])
