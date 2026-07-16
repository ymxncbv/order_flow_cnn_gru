"""History-coverage types shared by candle_builder.py and build.py.

Separates two genuinely different questions (per Milestone 2 review):
  - History availability: when does the dataset actually begin/end?
  - Integrity check: did the downloaded archive begin where we expected it to?

A candle can only be certified complete if our actual data coverage extends all the way back
to (and, for the last candle, up to) its grid boundary - regardless of whether that boundary
happens to match some separately configured "expected" timestamp.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HistoryCoverage:
    """start_ms: the actual earliest timestamp our data covers for this symbol's history.
    Only constrains the very first ingested month - for any later month, callers should pass
    the month's own start (no artificial constraint), since prior months already established
    continuous coverage up to that boundary.
    """
    start_ms: int
    end_ms_exclusive: int | None = None


class PartitionCoverageError(RuntimeError):
    """A canonical trade fell outside the requested symbol/year/month partition - e.g. the
    wrong Bronze file was passed, or a partition contains mixed months. Fatal: silently
    dropping out-of-partition rows via a left-join would be a dangerous silent failure."""


class UnsortedBronzeError(RuntimeError):
    """Bronze rows were not encountered in non-decreasing (transact_time_ms, agg_trade_id)
    order (or agg_trade_id was not globally non-decreasing) during a streaming scan. This
    pipeline fails explicitly rather than falling back to an out-of-core external sort - real
    Binance archives are documented as sequentially ordered, so this path is not expected to be
    hit in practice; if it is, the partition needs manual investigation before reprocessing."""
