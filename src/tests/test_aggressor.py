"""Explicit examples required by systemplan.txt section 4.3 for the aggressor-side rule."""
import pyarrow as pa

from src.candles.aggressor import aggressor_sign_column, aggressor_sign_from_is_buyer_maker


def test_buyer_is_taker_means_aggressive_buy():
    # is_buyer_maker == False -> buyer is the taker -> aggressive side = BUY -> +1
    assert aggressor_sign_from_is_buyer_maker(False) == 1


def test_buyer_is_maker_means_aggressive_sell():
    # is_buyer_maker == True -> buyer is the maker, seller is the taker -> aggressive side = SELL -> -1
    assert aggressor_sign_from_is_buyer_maker(True) == -1


def test_vectorized_column_matches_scalar_examples():
    col = pa.array([False, True, False, True])
    result = aggressor_sign_column(col).to_pylist()
    assert result == [1, -1, 1, -1]
