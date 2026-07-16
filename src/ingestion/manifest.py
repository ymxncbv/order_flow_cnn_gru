"""Per-source-version immutable manifest records (FR-A/§7), plus a regenerable compacted
table for UI queries. The manifest files are the lineage record of truth; the orchestrator's
SQLite job registry is only an operational index on top of them.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.common.paths import COMPACTED_MANIFEST_TABLE_PATH, MANIFEST_ROOT


@dataclass
class ManifestRecord:
    source_url: str
    filename: str
    symbol: str
    market: str
    data_type: str
    year: int
    month: int
    download_time_utc: str
    file_size_bytes: int
    expected_sha256: str
    actual_sha256: str
    checksum_valid: bool
    parser_version: str
    data_version: str  # == actual_sha256, since a replaced archive gets a new checksum
    parse_status: str  # "ok" | "failed"
    validation_status: str  # "ok" | "failed"

    source_data_row_count: int
    bronze_row_count: int
    exact_duplicate_count: int
    conflicting_duplicate_count: int
    bronze_artifact_sha256: str
    bronze_schema_hash: str
    source_row_order_preserved: bool
    source_checksum_text: str

    minimum_timestamp_ms: int
    maximum_timestamp_ms: int
    minimum_agg_trade_id: int
    maximum_agg_trade_id: int

    header_was_present: bool
    bronze_partition_path: str

    expected_min_timestamp_check: str | None = None  # "passed" | "older_data_found" | "missing_history" | None
    error_message: str | None = None


def manifest_dir(symbol: str, year: int, month: int, source_sha256: str) -> Path:
    return (
        MANIFEST_ROOT
        / f"symbol={symbol}"
        / f"year={year:04d}"
        / f"month={month:02d}"
        / f"source_sha256={source_sha256}"
    )


def write_manifest(record: ManifestRecord) -> Path:
    """Writes an immutable manifest.json under a directory keyed by source_sha256, so a
    replacement archive (Binance can correct files post-hoc, per section 4.1) creates a new
    directory rather than overwriting an existing one."""
    out_dir = manifest_dir(record.symbol, record.year, record.month, record.actual_sha256)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "manifest.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text())
        if existing != asdict(record):
            raise RuntimeError(
                f"manifest at {out_path} already exists with different content - "
                "this should be unreachable since the directory is keyed by content hash"
            )
        return out_path
    out_path.write_text(json.dumps(asdict(record), indent=2, sort_keys=True))
    return out_path


def list_manifests() -> list[ManifestRecord]:
    records = []
    if not MANIFEST_ROOT.exists():
        return records
    for manifest_path in MANIFEST_ROOT.rglob("manifest.json"):
        data = json.loads(manifest_path.read_text())
        records.append(ManifestRecord(**data))
    return records


def rebuild_compacted_table() -> Path:
    """Regenerable summary table for fast UI queries - never the source of truth."""
    records = list_manifests()
    COMPACTED_MANIFEST_TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return COMPACTED_MANIFEST_TABLE_PATH
    table = pa.table({field_name: [getattr(r, field_name) for r in records]
                      for field_name in asdict(records[0]).keys()})
    pq.write_table(table, COMPACTED_MANIFEST_TABLE_PATH)
    return COMPACTED_MANIFEST_TABLE_PATH
