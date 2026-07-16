"""Top-level orchestration of the FR-A ZIP-deletion transaction (Milestone 1).

ingest_month() is the single entry point used by both the CLI/tests and the orchestration
web app's job task (webapp/backend/app/tasks.py). It performs, in order:

  1. download + verify checksum (never proceeds past a checksum mismatch)
  2. extract + parse the CSV into a lossless Bronze table (fatal on any unparseable row)
  3. write Bronze to a temporary path
  4. reopen + validate row count, compute artifact hash and summary stats
  5. check the actual-vs-expected minimum timestamp (first month only)
  6. commit the immutable per-source-version manifest
  7. atomically publish the Bronze partition (temp -> final rename)
  8. only now delete the scratch ZIP and extracted CSV

Any failure before step 7 leaves the scratch ZIP (and extracted CSV, and any partial temp
Bronze file) in place for diagnosis, and never marks the ingestion successful.
"""
from __future__ import annotations

import datetime as dt
import shutil
from pathlib import Path
from typing import Callable

from src.common.hashing import content_hash
from src.common.paths import BRONZE_ROOT, SCRATCH_ROOT
from src.ingestion.bronze_writer import (
    BronzeValidationError,
    extract_single_csv,
    reopen_and_validate,
    write_bronze_parquet,
)
from src.ingestion.downloader import (
    ChecksumMismatchError,
    DownloadError,
    archive_filename,
    download_and_verify,
    zip_url,
)
from src.ingestion.manifest import ManifestRecord, write_manifest
from src.ingestion.parser import AggTradeParseError, parse_aggtrades_csv
from src.ingestion.schema import BRONZE_SCHEMA, PARSER_VERSION


class MissingHistoryError(RuntimeError):
    """Raised when actual data starts later than expected_min_timestamp_utc and the caller
    did not explicitly override - systemplan.txt 8.5: 'report missing expected history and
    stop unless explicitly overridden'."""


def _iso_to_ms(iso_text: str) -> int:
    parsed = dt.datetime.fromisoformat(iso_text.replace("Z", "+00:00"))
    return int(parsed.timestamp() * 1000)


def bronze_partition_dir(bronze_root: Path, symbol: str, year: int, month: int) -> Path:
    return bronze_root / "aggtrades" / f"symbol={symbol}" / f"year={year:04d}" / f"month={month:02d}"


def ingest_month(
    symbol: str,
    year: int,
    month: int,
    *,
    market: str = "futures_um",
    data_type: str = "aggTrades",
    scratch_dir: Path = SCRATCH_ROOT,
    bronze_root: Path = BRONZE_ROOT,
    expected_min_timestamp_utc: str | None = None,
    is_first_month: bool = False,
    allow_missing_history_override: bool = False,
    run_id: str | None = None,
    progress_cb: Callable[[str, int, int | None], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
) -> ManifestRecord:
    """run_id, if given, scopes the scratch subdirectory to this specific invocation (e.g. an
    orchestrator job id) so that two invocations for the same symbol/year/month can never
    collide on the same scratch path - which matters because a *falsely* stale-detected job
    (heartbeat gap during a long blocking stage) can get re-enqueued while the original run is
    still genuinely alive, and both would otherwise race on identical file paths."""
    def report(stage: str, current: int, total: int | None = None) -> None:
        if progress_cb is not None:
            progress_cb(stage, current, total)

    filename = archive_filename(symbol, year, month)
    scratch_subdir = f"{symbol}-{year:04d}-{month:02d}" + (f"-{run_id}" if run_id else "")
    month_scratch = scratch_dir / scratch_subdir
    month_scratch.mkdir(parents=True, exist_ok=True)

    report("downloading", 0, None)
    try:
        downloaded = download_and_verify(
            symbol, year, month, month_scratch,
            progress_cb=lambda done, total: report("downloading", done, total),
            should_abort=should_abort,
        )
    except (ChecksumMismatchError, DownloadError):
        raise  # zip (if any) retained in month_scratch for diagnosis

    report("extracting", 0, None)
    csv_path = extract_single_csv(downloaded.zip_path, month_scratch)

    report("parsing", 0, None)
    try:
        parsed = parse_aggtrades_csv(csv_path, filename, downloaded.actual_sha256)
    except AggTradeParseError:
        raise  # zip + extracted csv retained for diagnosis

    report("writing_bronze", 0, parsed.source_data_row_count)
    partition_dir = bronze_partition_dir(bronze_root, symbol, year, month)
    tmp_suffix = f".tmp-{run_id}" if run_id else ".tmp"
    tmp_path = partition_dir / f"part-000.parquet{tmp_suffix}"
    final_path = partition_dir / "part-000.parquet"
    write_bronze_parquet(parsed.table, tmp_path)

    report("validating", 0, None)
    try:
        validation = reopen_and_validate(tmp_path, parsed.source_data_row_count)
    except BronzeValidationError:
        raise  # tmp bronze + zip + extracted csv retained for diagnosis

    expected_min_check: str | None = None
    if is_first_month and expected_min_timestamp_utc is not None:
        expected_ms = _iso_to_ms(expected_min_timestamp_utc)
        actual_ms = validation.min_timestamp_ms
        if actual_ms == expected_ms:
            expected_min_check = "passed"
        elif actual_ms < expected_ms:
            expected_min_check = "older_data_found"  # report, do not discard
        else:
            expected_min_check = "missing_history"
            if not allow_missing_history_override:
                raise MissingHistoryError(
                    f"actual minimum timestamp {actual_ms} is after expected "
                    f"{expected_ms} ({expected_min_timestamp_utc}) - stopping without "
                    "publishing this Bronze partition. Re-run with an explicit override "
                    "if this gap is expected."
                )

    checksum_text = f"{downloaded.expected_sha256}  {filename}"
    record = ManifestRecord(
        source_url=zip_url(symbol, year, month),
        filename=filename,
        symbol=symbol,
        market=market,
        data_type=data_type,
        year=year,
        month=month,
        download_time_utc=dt.datetime.utcnow().isoformat(),
        file_size_bytes=downloaded.file_size_bytes,
        expected_sha256=downloaded.expected_sha256,
        actual_sha256=downloaded.actual_sha256,
        checksum_valid=downloaded.checksum_valid,
        parser_version=PARSER_VERSION,
        data_version=downloaded.actual_sha256,
        parse_status="ok",
        validation_status="ok",
        source_data_row_count=parsed.source_data_row_count,
        bronze_row_count=validation.row_count,
        exact_duplicate_count=parsed.exact_duplicate_count,
        conflicting_duplicate_count=parsed.conflicting_duplicate_count,
        bronze_artifact_sha256=validation.bronze_artifact_sha256,
        bronze_schema_hash=content_hash(str(BRONZE_SCHEMA)),
        source_row_order_preserved=True,
        source_checksum_text=checksum_text,
        minimum_timestamp_ms=validation.min_timestamp_ms,
        maximum_timestamp_ms=validation.max_timestamp_ms,
        minimum_agg_trade_id=validation.min_agg_trade_id,
        maximum_agg_trade_id=validation.max_agg_trade_id,
        header_was_present=parsed.header_was_present,
        bronze_partition_path=str(final_path),
        expected_min_timestamp_check=expected_min_check,
    )

    report("committing_manifest", 0, None)
    write_manifest(record)

    report("publishing", 0, None)
    tmp_path.replace(final_path)  # atomic rename (FR-A step 10)

    report("cleaning_up", 0, None)
    shutil.rmtree(month_scratch, ignore_errors=True)  # deletes zip + extracted csv

    report("done", 1, 1)
    return record
