import math

import pyarrow as pa
import pytest

from src.candles.candle_builder import build_candles
from src.candles.coverage import HistoryCoverage
from src.candles.enrichment import (
    GridMappingError,
    InvalidCandleGridError,
    build_enriched_trades,
    validate_candle_grid,
)

MONTH_START = 1622505600000  # 2021-06-01T00:00:00Z
INTERVAL_MS = 300_000


def _canonical_table(rows: list[dict]) -> pa.Table:
    return pa.table({
        "agg_trade_id": pa.array([r["agg_trade_id"] for r in rows], type=pa.int64()),
        "price": pa.array([r["price"] for r in rows], type=pa.float64()),
        "quantity": pa.array([r["quantity"] for r in rows], type=pa.float64()),
        "first_trade_id": pa.array([r["agg_trade_id"] for r in rows], type=pa.int64()),
        "last_trade_id": pa.array([r["agg_trade_id"] for r in rows], type=pa.int64()),
        "transact_time_ms": pa.array([r["transact_time_ms"] for r in rows], type=pa.int64()),
        "is_buyer_maker": pa.array([r["is_buyer_maker"] for r in rows], type=pa.bool_()),
        "quote_notional": pa.array([r["price"] * r["quantity"] for r in rows], type=pa.float64()),
        "aggressor_sign": pa.array([-1 if r["is_buyer_maker"] else 1 for r in rows], type=pa.int8()),
    })


def _row(agg_trade_id, price, quantity, transact_time_ms, is_buyer_maker):
    return {"agg_trade_id": agg_trade_id, "price": price, "quantity": quantity,
            "transact_time_ms": transact_time_ms, "is_buyer_maker": is_buyer_maker}


def _candles_for(rows):
    coverage = HistoryCoverage(start_ms=MONTH_START)
    candles, _ = build_candles(_canonical_table(rows), "BTCUSDT", 2021, 6, coverage)
    return candles


def test_trade_at_open_has_zero_relative_bps():
    rows = [_row(1, 100.0, 1.0, MONTH_START + 1000, False)]
    canonical = _canonical_table(rows)
    candles = _candles_for(rows)
    enriched = build_enriched_trades(canonical, candles)
    assert enriched.to_pydict()["relative_bps"][0] == pytest.approx(0.0)


def test_trade_above_open_has_positive_relative_bps():
    rows = [
        _row(1, 100.0, 1.0, MONTH_START + 1000, False),
        _row(2, 101.0, 1.0, MONTH_START + 2000, False),
    ]
    canonical = _canonical_table(rows)
    candles = _candles_for(rows)
    enriched = build_enriched_trades(canonical, candles)
    assert enriched.to_pydict()["relative_bps"][1] > 0
    assert enriched.to_pydict()["relative_bps"][1] == pytest.approx(10000 * math.log(101.0 / 100.0))


def test_trade_below_open_has_negative_relative_bps():
    rows = [
        _row(1, 100.0, 1.0, MONTH_START + 1000, False),
        _row(2, 99.0, 1.0, MONTH_START + 2000, False),
    ]
    canonical = _canonical_table(rows)
    candles = _candles_for(rows)
    enriched = build_enriched_trades(canonical, candles)
    assert enriched.to_pydict()["relative_bps"][1] < 0


def test_missing_grid_row_is_fatal():
    good_candles = _candles_for([_row(1, 100.0, 1.0, MONTH_START + 1000, False)])
    # drop a row from the middle to break grid regularity
    corrupted = pa.concat_tables([good_candles.slice(0, 5), good_candles.slice(7)])
    with pytest.raises(InvalidCandleGridError):
        validate_candle_grid(corrupted)


def test_duplicate_grid_start_is_fatal():
    good_candles = _candles_for([_row(1, 100.0, 1.0, MONTH_START + 1000, False)])
    corrupted = pa.concat_tables([good_candles.slice(0, 3), good_candles.slice(2)])
    with pytest.raises(InvalidCandleGridError):
        validate_candle_grid(corrupted)


def test_trade_outside_grid_is_fatal():
    rows = [_row(1, 100.0, 1.0, MONTH_START + 1000, False)]
    canonical = _canonical_table(rows)
    candles = _candles_for(rows)
    # a trade timestamped in July, way past this June grid
    out_of_range = _canonical_table([_row(2, 100.0, 1.0, MONTH_START + 40 * 24 * 3600 * 1000, False)])
    with pytest.raises(GridMappingError):
        build_enriched_trades(out_of_range, candles)


def test_empty_canonical_input_returns_typed_empty_table():
    rows = [_row(1, 100.0, 1.0, MONTH_START + 1000, False)]
    candles = _candles_for(rows)
    empty_canonical = _canonical_table([])
    enriched = build_enriched_trades(empty_canonical, candles)
    assert enriched.num_rows == 0
    assert "relative_bps" in enriched.column_names
    assert "candle_open" in enriched.column_names


def test_regeneration_matches_reference_logical_content():
    rows = [
        _row(1, 100.0, 1.0, MONTH_START + 1000, False),
        _row(2, 101.0, 2.0, MONTH_START + 610_000, True),
    ]
    canonical = _canonical_table(rows)
    candles = _candles_for(rows)
    first = build_enriched_trades(canonical, candles)
    second = build_enriched_trades(canonical, candles)
    assert first.to_pydict() == second.to_pydict()
