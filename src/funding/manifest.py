"""FundingManifest (systemplan.txt FR-F; Milestone 7): versioned, content-addressed funding-
rate history artifacts, downloaded/normalized/atomically-published the same way every other
artifact in this project is.

Scope note: unlike Bronze's strict immutability (a corrected archive gets a NEW checksum-keyed
directory, never overwriting the old one - FR-A), this module does not attempt to detect
Binance revising historical funding values after the fact. Funding data is small, low-stakes
relative to aggTrades, and correction-detection is not called for by the milestone plan; a
re-ingestion of the same range simply reuses the existing valid artifact (standard
content-addressed idempotency), same as labels/folds/features.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from src.common.artifacts import (
    clear_orphan_staging,
    ensure_valid_bundle_or_quarantine,
    publish_atomically,
    staging_dir_for,
)
from src.common.hashing import file_sha256, short_hash
from src.common.paths import FUNDING_ROOT
from src.funding.downloader import download_funding_history
from src.funding.normalizer import normalize_funding_rows

FUNDING_RATES_FILENAME = "funding_rates.parquet"
FUNDING_MANIFEST_FILENAME = "funding_manifest.json"
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"


class InsufficientFundingCoverageError(RuntimeError):
    """The downloaded funding history does not cover the requested range - e.g. the source
    range extends earlier than Binance's futures listing date, or a request returned zero
    rows for a range that should have funding events roughly every 8 hours."""


@dataclass
class FundingBuildResult:
    symbol: str
    artifact_id: str
    range_start_ms: int
    range_end_ms: int
    row_count: int
    funding_rates_path: str
    manifest_path: str
    reused_existing: bool = False


def funding_artifact_dir(funding_root: Path, symbol: str, artifact_id: str) -> Path:
    return funding_root / f"symbol={symbol}" / f"artifact={artifact_id}"


def compute_funding_artifact_id(symbol: str, start_ms: int, end_ms: int, code_version: str) -> str:
    return short_hash({"symbol": symbol, "start_ms": start_ms, "end_ms": end_ms,
                        "code_version": code_version})


def build_funding_history(
    symbol: str, start_ms: int, end_ms: int, *, code_version: str = "v1",
    funding_root: Path = FUNDING_ROOT, run_id: str | None = None,
    minimum_expected_rows: int = 1,
) -> FundingBuildResult:
    artifact_id = compute_funding_artifact_id(symbol, start_ms, end_ms, code_version)
    final_dir = funding_artifact_dir(funding_root, symbol, artifact_id)
    if ensure_valid_bundle_or_quarantine(final_dir, artifact_id):
        manifest = json.loads((final_dir / FUNDING_MANIFEST_FILENAME).read_text())
        return FundingBuildResult(
            symbol=symbol, artifact_id=artifact_id, range_start_ms=start_ms, range_end_ms=end_ms,
            row_count=manifest["row_count"],
            funding_rates_path=str(final_dir / FUNDING_RATES_FILENAME),
            manifest_path=str(final_dir / FUNDING_MANIFEST_FILENAME), reused_existing=True,
        )

    raw_rows = download_funding_history(symbol, start_ms, end_ms)
    table = normalize_funding_rows(raw_rows, symbol)
    if table.num_rows < minimum_expected_rows:
        raise InsufficientFundingCoverageError(
            f"only {table.num_rows} funding row(s) returned for {symbol} "
            f"[{start_ms}, {end_ms}) - expected at least {minimum_expected_rows}"
        )

    symbol_dir = funding_root / f"symbol={symbol}"
    clear_orphan_staging(symbol_dir, artifact_id)
    staging = staging_dir_for(symbol_dir, artifact_id, run_id)
    staging.mkdir(parents=True)
    pq.write_table(table, staging / FUNDING_RATES_FILENAME, compression="zstd")

    funding_times = table.column("funding_time_ms").to_pylist()
    manifest = {
        "symbol": symbol,
        "artifact_id": artifact_id,
        "code_version": code_version,
        "range_start_ms": start_ms,
        "range_end_ms": end_ms,
        "row_count": table.num_rows,
        "min_funding_time_ms": min(funding_times) if funding_times else None,
        "max_funding_time_ms": max(funding_times) if funding_times else None,
        "source_url": "https://fapi.binance.com/fapi/v1/fundingRate",
        "downloaded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    (staging / FUNDING_MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2, sort_keys=True))

    _validate_funding_staging(staging, artifact_id)

    bundle_manifest = {
        "artifact_id": artifact_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": {
            name: file_sha256(str(staging / name))
            for name in (FUNDING_RATES_FILENAME, FUNDING_MANIFEST_FILENAME)
        },
    }
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text(json.dumps(bundle_manifest, indent=2, sort_keys=True))
    publish_atomically(staging, final_dir)

    return FundingBuildResult(
        symbol=symbol, artifact_id=artifact_id, range_start_ms=start_ms, range_end_ms=end_ms,
        row_count=table.num_rows, funding_rates_path=str(final_dir / FUNDING_RATES_FILENAME),
        manifest_path=str(final_dir / FUNDING_MANIFEST_FILENAME), reused_existing=False,
    )


class FundingArtifactValidationError(RuntimeError):
    """The staged funding bundle failed reload/consistency validation - never published."""


def _validate_funding_staging(staging: Path, artifact_id: str) -> None:
    try:
        table = pq.read_table(str(staging / FUNDING_RATES_FILENAME))
        manifest = json.loads((staging / FUNDING_MANIFEST_FILENAME).read_text())
    except Exception as exc:  # noqa: BLE001
        raise FundingArtifactValidationError(f"staged funding bundle failed to reload: {exc}") from exc
    if manifest.get("artifact_id") != artifact_id:
        raise FundingArtifactValidationError("funding_manifest.json artifact_id mismatch")
    if table.num_rows != manifest.get("row_count"):
        raise FundingArtifactValidationError(
            f"funding_rates.parquet rows ({table.num_rows}) != manifest row_count "
            f"({manifest.get('row_count')})"
        )
    times = table.column("funding_time_ms").to_pylist()
    if times != sorted(times) or len(set(times)) != len(times):
        raise FundingArtifactValidationError("funding_rates.parquet is not sorted+unique by funding_time_ms")


def list_funding_manifests(funding_root: Path = FUNDING_ROOT) -> list[dict]:
    from src.common.artifacts import STAGING_PREFIX, verify_bundle

    manifests = []
    if not funding_root.exists():
        return manifests
    for manifest_path in funding_root.rglob(FUNDING_MANIFEST_FILENAME):
        if STAGING_PREFIX in str(manifest_path):
            continue
        artifact_dir_path = manifest_path.parent
        artifact_id = artifact_dir_path.name.split("=", 1)[-1]
        if not verify_bundle(artifact_dir_path, artifact_id):
            continue
        manifests.append(json.loads(manifest_path.read_text()))
    return manifests


def load_funding_rates_covering(symbol: str, start_ms: int, end_ms: int,
                                 funding_root: Path = FUNDING_ROOT):
    """Returns a sorted funding_rate table covering [start_ms, end_ms), or None if no ingested
    artifact fully covers that range. This - not any static config flag - is the source of
    truth the backtester uses to decide "historically observed" vs. "configured allowance"
    funding provenance (FR-F): a boolean setting could drift out of sync with what has
    actually been ingested, silently misreporting provenance."""
    import pyarrow.compute as pc

    best = None
    for manifest in list_funding_manifests(funding_root):
        if manifest["symbol"] != symbol:
            continue
        if manifest["range_start_ms"] <= start_ms and manifest["range_end_ms"] >= end_ms:
            if best is None or manifest["range_end_ms"] - manifest["range_start_ms"] < \
                    best["range_end_ms"] - best["range_start_ms"]:
                best = manifest  # prefer the tightest covering artifact
    if best is None:
        return None
    table = pq.read_table(str(
        funding_artifact_dir(funding_root, symbol, best["artifact_id"]) / FUNDING_RATES_FILENAME
    ))
    mask = pc.and_(
        pc.greater_equal(table.column("funding_time_ms"), start_ms),
        pc.less(table.column("funding_time_ms"), end_ms),
    )
    return table.filter(mask)
