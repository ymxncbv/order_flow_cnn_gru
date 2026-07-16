"""Top-level orchestration for Milestone 2, analogous to src/ingestion/ingest.py's role for
Milestone 1: build_month_candles() is the single entry point used by both the orchestration
web app's job task and any CLI/test caller.

Both build_month_candles() and rebuild_enriched_cache() stream Bronze in bounded-size batches
(src.candles.canonical.iter_canonical_batches) rather than loading a whole month into memory -
see the module docstrings in canonical.py/candle_builder.py/enrichment.py for why.

Only the compact candle table is written permanently (FR-B). The full per-trade enriched view
is never written as a permanent artifact by this module - rebuild_enriched_cache() writes it to
the ephemeral data/silver/ tier, deletable and regenerable at any time from Bronze + the candle
table alone (proved by the Milestone 2 verification: deleting the cache and rebuilding produces
the same logical content).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import pyarrow.parquet as pq

from src.candles.candle_builder import CandleBuildReport, DEFAULT_INTERVAL_MS, build_candles_from_batches
from src.candles.canonical import CanonicalStats, iter_canonical_batches
from src.candles.coverage import HistoryCoverage
from src.candles.enrichment import iter_enriched_batches
from src.common.paths import BRONZE_ROOT, CANDLES_ROOT, SILVER_ROOT
from src.ingestion.ingest import bronze_partition_dir
from src.ingestion.manifest import list_manifests

REPORT_FILENAME = "report.json"
DEFAULT_BATCH_SIZE = 2_000_000


@dataclass
class CandleBuildResult:
    report: CandleBuildReport
    candle_table_path: str
    coverage_start_ms: int


def candle_partition_dir(candles_root: Path, symbol: str, year: int, month: int,
                          interval_ms: int = DEFAULT_INTERVAL_MS) -> Path:
    interval_label = f"{interval_ms // 60_000}m"
    return (candles_root / f"interval={interval_label}" / f"symbol={symbol}"
            / f"year={year:04d}" / f"month={month:02d}")


def _month_key(year: int, month: int) -> tuple[int, int]:
    return (year, month)


def lookup_history_coverage(symbol: str, year: int, month: int,
                            interval_ms: int = DEFAULT_INTERVAL_MS) -> HistoryCoverage:
    """Only the globally-earliest ingested month for this symbol gets a real coverage
    constraint (the actual minimum timestamp Milestone 1 reported for that month). Every later
    month's coverage starts exactly at its own month boundary - prior months already established
    continuous coverage up to that point, so no artificial "incomplete start" is imposed there.
    """
    records = [r for r in list_manifests() if r.symbol == symbol]
    if not records:
        raise FileNotFoundError(f"no ingestion manifest found for symbol {symbol}")

    earliest = min(records, key=lambda r: _month_key(r.year, r.month))
    from src.candles.candle_builder import _month_start_ms  # local import: internal helper

    if _month_key(year, month) == _month_key(earliest.year, earliest.month):
        return HistoryCoverage(start_ms=earliest.minimum_timestamp_ms)
    return HistoryCoverage(start_ms=_month_start_ms(year, month))


def build_month_candles(
    symbol: str,
    year: int,
    month: int,
    *,
    bronze_root: Path = BRONZE_ROOT,
    candles_root: Path = CANDLES_ROOT,
    run_id: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress_cb: Callable[[str, int, int | None], None] | None = None,
) -> CandleBuildResult:
    def report_stage(stage: str, current: int = 0, total: int | None = None) -> None:
        if progress_cb is not None:
            progress_cb(stage, current, total)

    report_stage("looking_up_coverage")
    coverage = lookup_history_coverage(symbol, year, month)

    bronze_path = bronze_partition_dir(bronze_root, symbol, year, month) / "part-000.parquet"
    if not bronze_path.exists():
        raise FileNotFoundError(str(bronze_path))

    report_stage("streaming_canonical_and_candles")
    canonical_stats = CanonicalStats()
    canonical_batches = iter_canonical_batches(str(bronze_path), batch_size=batch_size, stats=canonical_stats)
    candles_table, candle_report = build_candles_from_batches(
        canonical_batches, symbol, year, month, coverage, canonical_stats=canonical_stats,
    )

    report_stage("publishing")
    partition_dir = candle_partition_dir(candles_root, symbol, year, month)
    partition_dir.mkdir(parents=True, exist_ok=True)
    tmp_suffix = f".tmp-{run_id}" if run_id else ".tmp"
    tmp_path = partition_dir / f"candles.parquet{tmp_suffix}"
    final_path = partition_dir / "candles.parquet"
    pq.write_table(candles_table, tmp_path, compression="zstd")
    tmp_path.replace(final_path)

    # Sidecar report (mirrors the ingestion manifest pattern) so the API can list build
    # results without re-reading every candles.parquet's full contents.
    report_dict = {
        "symbol": symbol, "year": year, "month": month,
        "coverage_start_ms": coverage.start_ms,
        "candle_table_path": str(final_path),
        **asdict(candle_report),
    }
    (partition_dir / REPORT_FILENAME).write_text(json.dumps(report_dict, indent=2, sort_keys=True))

    report_stage("done", 1, 1)
    return CandleBuildResult(
        report=candle_report,
        candle_table_path=str(final_path),
        coverage_start_ms=coverage.start_ms,
    )


def list_candle_reports(candles_root: Path = CANDLES_ROOT) -> list[dict]:
    reports = []
    if not candles_root.exists():
        return reports
    for report_path in candles_root.rglob(REPORT_FILENAME):
        reports.append(json.loads(report_path.read_text()))
    return reports


def enriched_partition_dir(silver_root: Path, symbol: str, year: int, month: int,
                           interval_ms: int = DEFAULT_INTERVAL_MS) -> Path:
    interval_label = f"{interval_ms // 60_000}m"
    return (silver_root / "enriched_trades" / f"interval={interval_label}"
            / f"symbol={symbol}" / f"year={year:04d}" / f"month={month:02d}")


def rebuild_enriched_cache(
    symbol: str,
    year: int,
    month: int,
    *,
    bronze_root: Path = BRONZE_ROOT,
    candles_root: Path = CANDLES_ROOT,
    silver_root: Path = SILVER_ROOT,
    run_id: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Path:
    """Deterministically regenerates the ephemeral enriched-trade cache for one month from
    Bronze + the (already-built, permanent) candle table, streaming throughout. Safe to call
    any time after build_month_candles() has run for this month; safe to delete the output and
    re-run this."""
    bronze_path = bronze_partition_dir(bronze_root, symbol, year, month) / "part-000.parquet"
    if not bronze_path.exists():
        raise FileNotFoundError(str(bronze_path))

    candle_path = candle_partition_dir(candles_root, symbol, year, month) / "candles.parquet"
    if not candle_path.exists():
        raise FileNotFoundError(str(candle_path))
    candles_table = pq.read_table(str(candle_path))

    canonical_batches = iter_canonical_batches(str(bronze_path), batch_size=batch_size)
    enriched_batches = iter_enriched_batches(canonical_batches, candles_table)

    partition_dir = enriched_partition_dir(silver_root, symbol, year, month)
    partition_dir.mkdir(parents=True, exist_ok=True)
    tmp_suffix = f".tmp-{run_id}" if run_id else ".tmp"
    tmp_path = partition_dir / f"part-000.parquet{tmp_suffix}"
    final_path = partition_dir / "part-000.parquet"

    writer = None
    try:
        for batch in enriched_batches:
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, batch.schema, compression="zstd")
            writer.write_batch(batch)
    finally:
        if writer is not None:
            writer.close()

    if writer is None:
        # Zero-row canonical stream: still produce a correctly-typed, empty output file.
        from src.candles.enrichment import build_enriched_trades
        from src.ingestion.schema import SOURCE_FIELDS
        import pyarrow as pa
        empty_canonical = pq.read_table(str(bronze_path), columns=SOURCE_FIELDS).slice(0, 0)
        empty_canonical = empty_canonical.append_column(
            "quote_notional", pa.array([], type=pa.float64())
        ).append_column("aggressor_sign", pa.array([], type=pa.int8()))
        empty_enriched = build_enriched_trades(empty_canonical, candles_table)
        pq.write_table(empty_enriched, tmp_path, compression="zstd")

    tmp_path.replace(final_path)
    return final_path
