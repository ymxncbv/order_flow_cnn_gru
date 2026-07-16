"""Bronze parquet writer with the reopen/validate/hash steps required before the FR-A
ZIP-deletion transaction may proceed to its final atomic rename + delete.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.common.hashing import file_sha256


class BronzeValidationError(RuntimeError):
    pass


def extract_single_csv(zip_path: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        csv_members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(csv_members) != 1:
            raise BronzeValidationError(
                f"{zip_path}: expected exactly 1 CSV member, found {csv_members}"
            )
        member = csv_members[0]
        extracted_path = zf.extract(member, path=dest_dir)
    return Path(extracted_path)


def write_bronze_parquet(table: pa.Table, tmp_path: Path) -> None:
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, tmp_path, compression="zstd")


@dataclass
class BronzeValidation:
    row_count: int
    min_timestamp_ms: int
    max_timestamp_ms: int
    min_agg_trade_id: int
    max_agg_trade_id: int
    bronze_artifact_sha256: str


def reopen_and_validate(path: Path, expected_row_count: int) -> BronzeValidation:
    """FR-A steps 5-8: reopen the just-written Bronze parquet, confirm the row count matches
    what was parsed, and compute the artifact hash + summary stats stored in the manifest."""
    try:
        table = pq.read_table(path, columns=["transact_time_ms", "agg_trade_id"])
    except Exception as exc:  # noqa: BLE001 - any reopen failure is fatal for this transaction
        raise BronzeValidationError(f"failed to reopen {path}: {exc}") from exc

    if table.num_rows != expected_row_count:
        raise BronzeValidationError(
            f"{path}: reopened row count {table.num_rows} != parsed row count {expected_row_count}"
        )

    ts_col = table.column("transact_time_ms")
    id_col = table.column("agg_trade_id")
    return BronzeValidation(
        row_count=table.num_rows,
        min_timestamp_ms=pc.min(ts_col).as_py(),
        max_timestamp_ms=pc.max(ts_col).as_py(),
        min_agg_trade_id=pc.min(id_col).as_py(),
        max_agg_trade_id=pc.max(id_col).as_py(),
        bronze_artifact_sha256=file_sha256(str(path)),
    )
