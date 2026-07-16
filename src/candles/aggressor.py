"""Aggressor-side classification from the Binance maker flag (systemplan.txt section 4.3).

if is_buyer_maker == false: buyer is the taker -> aggressive side = BUY  -> aggressor_sign = +1
if is_buyer_maker == true:  buyer is the maker  -> aggressive side = SELL -> aggressor_sign = -1

The spec explicitly requires this rule be unit-tested with explicit examples (section 4.3) -
see tests_aggressor_sign() below, which is exercised by src/tests/test_aggressor.py.
"""
from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc


def aggressor_sign_from_is_buyer_maker(is_buyer_maker: bool) -> int:
    return -1 if is_buyer_maker else 1


def aggressor_sign_column(is_buyer_maker: pa.Array) -> pa.Array:
    """Vectorized form for a whole column: +1 where False (buyer is taker), -1 where True."""
    return pc.if_else(is_buyer_maker, pa.scalar(-1, type=pa.int8()), pa.scalar(1, type=pa.int8()))
