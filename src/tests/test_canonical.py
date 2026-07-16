import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.candles.canonical import (
    CanonicalStats,
    ConflictingDuplicateError,
    build_canonical_trades_reference,
    iter_canonical_batches,
)
from src.candles.coverage import UnsortedBronzeError
from src.ingestion.schema import PRICE_QUANTITY_DECIMAL


def _bronze_table(rows: list[dict]) -> pa.Table:
    return pa.table({
        "agg_trade_id": pa.array([r["agg_trade_id"] for r in rows], type=pa.int64()),
        "price": pa.array([r["price"] for r in rows]).cast(PRICE_QUANTITY_DECIMAL),
        "quantity": pa.array([r["quantity"] for r in rows]).cast(PRICE_QUANTITY_DECIMAL),
        "first_trade_id": pa.array([r["first_trade_id"] for r in rows], type=pa.int64()),
        "last_trade_id": pa.array([r["last_trade_id"] for r in rows], type=pa.int64()),
        "transact_time_ms": pa.array([r["transact_time_ms"] for r in rows], type=pa.int64()),
        "is_buyer_maker": pa.array([r["is_buyer_maker"] for r in rows], type=pa.bool_()),
    })


def _write_bronze(rows: list[dict], tmp_path: Path) -> str:
    path = tmp_path / "bronze.parquet"
    pq.write_table(_bronze_table(rows), path)
    return str(path)


def _row(agg_trade_id, price, quantity, transact_time_ms, is_buyer_maker, first=None, last=None):
    return {
        "agg_trade_id": agg_trade_id, "price": price, "quantity": quantity,
        "first_trade_id": first if first is not None else agg_trade_id,
        "last_trade_id": last if last is not None else agg_trade_id,
        "transact_time_ms": transact_time_ms, "is_buyer_maker": is_buyer_maker,
    }


def _collect(bronze_path: str, batch_size: int, stats: CanonicalStats) -> pa.Table:
    batches = list(iter_canonical_batches(bronze_path, batch_size=batch_size, stats=stats))
    return pa.Table.from_batches(batches) if batches else pa.table({})


def test_reference_exact_duplicates_collapsed_and_sorted():
    rows = [
        _row(2, "100.0", "1.0", 2000, False),
        _row(1, "99.0", "2.0", 1000, True),
        _row(1, "99.0", "2.0", 1000, True),  # exact dup
    ]
    result = build_canonical_trades_reference(_bronze_table(rows))
    assert result.stats.input_row_count == 3
    assert result.stats.canonical_row_count == 2
    assert result.stats.exact_duplicates_collapsed == 1
    assert result.table.column("agg_trade_id").to_pylist() == [1, 2]
    assert result.table.column("aggressor_sign").to_pylist() == [-1, 1]
    assert result.table.column("quote_notional").to_pylist() == [198.0, 100.0]


def test_reference_conflicting_duplicate_is_fatal():
    rows = [
        _row(1, "99.0", "2.0", 1000, True),
        _row(1, "99.5", "2.0", 1000, True),  # price differs!
    ]
    with pytest.raises(ConflictingDuplicateError):
        build_canonical_trades_reference(_bronze_table(rows))


def test_streaming_no_duplicates(tmp_path):
    rows = [_row(i, f"{100 + i}.0", "1.0", 1000 + i, i % 2 == 0) for i in range(10)]
    path = _write_bronze(rows, tmp_path)
    stats = CanonicalStats()
    table = _collect(path, batch_size=3, stats=stats)
    assert table.num_rows == 10
    assert stats.input_row_count == 10
    assert stats.canonical_row_count == 10
    assert stats.exact_duplicates_collapsed == 0
    assert table.column("agg_trade_id").to_pylist() == list(range(10))


def test_streaming_exact_duplicate_across_batch_boundary(tmp_path):
    # batch_size=2: rows [0,1 | 2,2 | 3,4] - the duplicate pair straddles a batch boundary.
    rows = [
        _row(0, "100.0", "1.0", 1000, False),
        _row(1, "101.0", "1.0", 1001, False),
        _row(2, "102.0", "1.0", 1002, False),
        _row(2, "102.0", "1.0", 1002, False),  # exact dup of previous, spans boundary
        _row(3, "103.0", "1.0", 1003, False),
    ]
    path = _write_bronze(rows, tmp_path)
    stats = CanonicalStats()
    table = _collect(path, batch_size=2, stats=stats)
    assert table.num_rows == 4
    assert stats.exact_duplicates_collapsed == 1
    assert table.column("agg_trade_id").to_pylist() == [0, 1, 2, 3]


def test_streaming_conflicting_duplicate_across_batch_boundary(tmp_path):
    rows = [
        _row(0, "100.0", "1.0", 1000, False),
        _row(1, "101.0", "1.0", 1001, False),
        _row(2, "102.0", "1.0", 1002, False),
        _row(2, "999.0", "1.0", 1002, False),  # conflicting: price differs
    ]
    path = _write_bronze(rows, tmp_path)
    stats = CanonicalStats()
    with pytest.raises(ConflictingDuplicateError):
        list(iter_canonical_batches(path, batch_size=2, stats=stats))


def test_streaming_out_of_order_is_fatal(tmp_path):
    rows = [
        _row(0, "100.0", "1.0", 1000, False),
        _row(1, "101.0", "1.0", 999, False),  # time goes backward
    ]
    path = _write_bronze(rows, tmp_path)
    with pytest.raises(UnsortedBronzeError):
        list(iter_canonical_batches(path, batch_size=10))


def test_streaming_id_reappearing_out_of_order_is_fatal(tmp_path):
    # Same timestamp progression but agg_trade_id decreases somewhere - the specific
    # pathological case that adjacent-only duplicate detection would otherwise miss.
    rows = [
        _row(5, "100.0", "1.0", 1000, False),
        _row(6, "101.0", "1.0", 1001, False),
        _row(3, "102.0", "1.0", 1002, False),  # id goes backward even though time increases
    ]
    path = _write_bronze(rows, tmp_path)
    with pytest.raises(UnsortedBronzeError):
        list(iter_canonical_batches(path, batch_size=10))


def test_streaming_empty_input(tmp_path):
    path = _write_bronze([], tmp_path)
    stats = CanonicalStats()
    batches = list(iter_canonical_batches(path, batch_size=10, stats=stats))
    assert batches == []
    assert stats.input_row_count == 0
    assert stats.canonical_row_count == 0


def test_streaming_matches_reference_on_small_data(tmp_path):
    rows = [_row(i, f"{100 + i}.5", "2.0", 1000 + i, i % 3 == 0) for i in range(37)]
    path = _write_bronze(rows, tmp_path)

    ref = build_canonical_trades_reference(_bronze_table(rows))
    stats = CanonicalStats()
    streamed = _collect(path, batch_size=4, stats=stats)

    assert streamed.column("agg_trade_id").to_pylist() == ref.table.column("agg_trade_id").to_pylist()
    assert streamed.column("quote_notional").to_pylist() == pytest.approx(
        ref.table.column("quote_notional").to_pylist()
    )
    assert streamed.column("aggressor_sign").to_pylist() == ref.table.column("aggressor_sign").to_pylist()
