import pyarrow as pa
import pytest

from src.candles.candle_builder import (
    CandleInvariantError,
    EmptyPartitionError,
    build_candles,
)
from src.candles.coverage import HistoryCoverage, PartitionCoverageError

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


def _full_coverage():
    return HistoryCoverage(start_ms=MONTH_START)


def test_basic_ohlc_and_missing_candle():
    rows = [
        _row(1, 100.0, 1.0, MONTH_START + 1000, False),
        _row(2, 105.0, 2.0, MONTH_START + 2000, True),
        _row(3, 95.0, 1.0, MONTH_START + 3000, False),
        # candle 1 deliberately skipped
        _row(4, 200.0, 3.0, MONTH_START + 600_500, False),
    ]
    candles, report = build_candles(_canonical_table(rows), "BTCUSDT", 2021, 6, _full_coverage())

    c0 = candles.slice(0, 1).to_pylist()[0]
    assert c0["open"] == 100.0
    assert c0["high"] == 105.0
    assert c0["low"] == 95.0
    assert c0["close"] == 95.0
    assert c0["base_volume"] == pytest.approx(4.0)
    assert c0["aggregate_record_count"] == 3
    assert c0["is_valid"] is True

    c1 = candles.slice(1, 1).to_pylist()[0]
    assert c1["is_valid"] is False
    assert c1["invalid_reason"] == "no_trades_within_coverage"

    c2 = candles.slice(2, 1).to_pylist()[0]
    assert c2["is_valid"] is True

    assert report.total_candle_slots == 30 * 24 * 12
    assert report.valid_candle_count == 2
    assert report.invariant_violations == []


def test_incomplete_history_start_candle_invalid():
    # Real-world case: actual data starts 29ms into the first candle, not exactly aligned.
    coverage = HistoryCoverage(start_ms=MONTH_START + 29)
    rows = [_row(1, 100.0, 1.0, MONTH_START + 1000, False)]
    candles, report = build_candles(_canonical_table(rows), "BTCUSDT", 2021, 6, coverage)
    c0 = candles.slice(0, 1).to_pylist()[0]
    assert c0["is_valid"] is False
    assert c0["invalid_reason"] == "incomplete_history_start"
    assert report.valid_candle_count == 0


def test_exactly_aligned_history_start_is_valid():
    coverage = HistoryCoverage(start_ms=MONTH_START)  # exactly candle-aligned
    rows = [_row(1, 100.0, 1.0, MONTH_START + 1000, False)]
    candles, report = build_candles(_canonical_table(rows), "BTCUSDT", 2021, 6, coverage)
    c0 = candles.slice(0, 1).to_pylist()[0]
    assert c0["is_valid"] is True
    assert report.valid_candle_count == 1


def test_reviewer_example_2021_06_14_case():
    """The review's own worked example, adapted to systemplan.txt's *hypothetical* expected
    timestamp (2021-06-14T06:04:10Z), which belongs to the 06:00-06:05 candle. That candle
    must be invalid; 06:05-06:10 is the first potentially valid candle."""
    coverage_start = MONTH_START + 13 * 24 * 3600 * 1000 + 6 * 3600 * 1000 + 4 * 60 * 1000 + 10 * 1000
    containing_candle_start = (coverage_start // INTERVAL_MS) * INTERVAL_MS
    next_candle_start = containing_candle_start + INTERVAL_MS

    coverage = HistoryCoverage(start_ms=coverage_start)
    rows = [
        _row(1, 100.0, 1.0, coverage_start + 500, False),           # inside 06:00 candle
        _row(2, 101.0, 1.0, next_candle_start + 1000, False),       # inside 06:05 candle
    ]
    candles, report = build_candles(_canonical_table(rows), "BTCUSDT", 2021, 6, coverage)
    by_start = {c["candle_start_ms"]: c for c in candles.to_pylist()}

    assert by_start[containing_candle_start]["is_valid"] is False
    assert by_start[containing_candle_start]["invalid_reason"] == "incomplete_history_start"
    assert by_start[next_candle_start]["is_valid"] is True

    # every candle before the coverage-start candle is before_available_history
    earlier = [c for c in candles.to_pylist() if c["candle_start_ms"] < containing_candle_start]
    assert all(c["invalid_reason"] == "before_available_history" for c in earlier)
    assert all(c["is_valid"] is False for c in earlier)


def test_same_timestamp_trades_ordered_by_agg_trade_id():
    # Canonical guarantees (time, id) ascending order; open/close must follow that, not
    # insertion order.
    rows = [
        _row(2, 105.0, 1.0, MONTH_START + 1000, False),
        _row(1, 100.0, 1.0, MONTH_START + 1000, False),  # same timestamp, lower id -> earlier
    ]
    # canonical.py would have sorted these; here we pass them pre-sorted to isolate candle logic
    rows_sorted = sorted(rows, key=lambda r: (r["transact_time_ms"], r["agg_trade_id"]))
    candles, _ = build_candles(_canonical_table(rows_sorted), "BTCUSDT", 2021, 6, _full_coverage())
    c0 = candles.slice(0, 1).to_pylist()[0]
    assert c0["open"] == 100.0  # id=1 came first despite being listed second originally
    assert c0["close"] == 105.0


def test_wrong_month_is_fatal():
    rows = [_row(1, 100.0, 1.0, MONTH_START + 1000, False)]  # June data
    with pytest.raises(PartitionCoverageError):
        build_candles(_canonical_table(rows), "BTCUSDT", 2021, 7, _full_coverage())  # asked for July


def test_mixed_month_input_is_fatal():
    july_start = 1625097600000  # 2021-07-01T00:00:00Z
    rows = [
        _row(1, 100.0, 1.0, MONTH_START + 1000, False),
        _row(2, 101.0, 1.0, july_start + 1000, False),
    ]
    with pytest.raises(PartitionCoverageError):
        build_candles(_canonical_table(rows), "BTCUSDT", 2021, 6, _full_coverage())


def test_empty_input_is_defined_error_not_crash():
    with pytest.raises(EmptyPartitionError):
        build_candles(_canonical_table([]), "BTCUSDT", 2021, 6, _full_coverage())


def test_injected_null_fails_invariants():
    rows = [_row(1, 100.0, 1.0, MONTH_START + 1000, False)]
    table = _canonical_table(rows)
    # Directly construct a candle table with a null high to simulate a bug in aggregation.
    from src.candles.candle_builder import _check_invariants
    candles, _ = build_candles(table, "BTCUSDT", 2021, 6, _full_coverage())
    idx = candles.schema.get_field_index("high")
    corrupted = candles.set_column(idx, "high", pa.array([None] + candles.column("high").to_pylist()[1:],
                                                          type=pa.float64()))
    violations = _check_invariants(corrupted)
    assert any("finite" in v for v in violations)


def test_injected_infinity_fails_invariants():
    rows = [_row(1, 100.0, 1.0, MONTH_START + 1000, False)]
    table = _canonical_table(rows)
    from src.candles.candle_builder import _check_invariants
    candles, _ = build_candles(table, "BTCUSDT", 2021, 6, _full_coverage())
    idx = candles.schema.get_field_index("close")
    corrupted = candles.set_column(
        idx, "close",
        pa.array([float("inf")] + candles.column("close").to_pylist()[1:], type=pa.float64())
    )
    violations = _check_invariants(corrupted)
    assert any("finite" in v for v in violations)


def test_vwap_matches_independent_calculation():
    rows = [
        _row(1, 100.0, 2.0, MONTH_START + 1000, False),
        _row(2, 110.0, 3.0, MONTH_START + 2000, True),
    ]
    candles, _ = build_candles(_canonical_table(rows), "BTCUSDT", 2021, 6, _full_coverage())
    c0 = candles.slice(0, 1).to_pylist()[0]
    expected_vwap = (100.0 * 2.0 + 110.0 * 3.0) / (2.0 + 3.0)
    assert c0["vwap"] == pytest.approx(expected_vwap)


def test_aggressive_volume_and_delta():
    rows = [
        _row(1, 100.0, 2.0, MONTH_START + 1000, False),  # buy
        _row(2, 110.0, 3.0, MONTH_START + 2000, True),   # sell
    ]
    candles, _ = build_candles(_canonical_table(rows), "BTCUSDT", 2021, 6, _full_coverage())
    c0 = candles.slice(0, 1).to_pylist()[0]
    assert c0["aggressive_buy_quote"] == pytest.approx(200.0)
    assert c0["aggressive_sell_quote"] == pytest.approx(330.0)
    assert c0["quote_volume"] == pytest.approx(530.0)
    assert c0["delta_quote"] == pytest.approx(200.0 - 330.0)
