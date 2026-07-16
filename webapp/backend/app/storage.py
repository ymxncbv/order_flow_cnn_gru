"""Storage-tier accounting and disk hard-stop checks (FR-B).

Every job that downloads or writes substantial data must call preflight_check() before
starting and refuse to run if there isn't enough free disk space, per the review's explicit
low-disk hard-stop requirement.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from webapp.backend.app.settings import settings

PERMANENT_TIERS = ["data/manifests", "data/bronze", "data/candles", "data/features",
                   "data/labels", "data/datasets", "models", "reports"]
EPHEMERAL_TIERS = ["data/scratch", "data/silver"]


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for entry in path.rglob("*"):
        if entry.is_file():
            total += entry.stat().st_size
    return total


@dataclass
class TierUsage:
    tier: str
    bytes_used: int
    permanent: bool


def tier_usage_report(root: Path | None = None) -> list[TierUsage]:
    root = root or settings.project_root
    report = []
    for tier in PERMANENT_TIERS:
        report.append(TierUsage(tier=tier, bytes_used=_dir_size_bytes(root / tier), permanent=True))
    for tier in EPHEMERAL_TIERS:
        report.append(TierUsage(tier=tier, bytes_used=_dir_size_bytes(root / tier), permanent=False))
    return report


@dataclass
class DiskStatus:
    free_bytes: int
    total_bytes: int
    used_bytes: int
    safety_reserve_bytes: int


def disk_status(path: Path | None = None) -> DiskStatus:
    path = path or settings.project_root
    usage = shutil.disk_usage(path)
    return DiskStatus(
        free_bytes=usage.free,
        total_bytes=usage.total,
        used_bytes=usage.used,
        safety_reserve_bytes=int(settings.safety_reserve_gb * (1 << 30)),
    )


class InsufficientDiskSpaceError(RuntimeError):
    pass


def preflight_check(estimated_download_bytes: int, estimated_temp_bytes: int,
                     path: Path | None = None) -> None:
    """Raise InsufficientDiskSpaceError if free space would drop below the safety reserve.

    available_space < estimated_download_size + estimated_temp_size + safety_reserve -> refuse.
    """
    status = disk_status(path)
    required = estimated_download_bytes + estimated_temp_bytes + status.safety_reserve_bytes
    if status.free_bytes < required:
        raise InsufficientDiskSpaceError(
            f"free space {status.free_bytes} bytes is below required {required} bytes "
            f"(download={estimated_download_bytes}, temp={estimated_temp_bytes}, "
            f"safety_reserve={status.safety_reserve_bytes})"
        )


def cleanup_ephemeral_tiers(root: Path | None = None, dry_run: bool = True) -> list[str]:
    """Delete everything under the ephemeral tiers (scratch, silver cache). Returns the list
    of paths removed (or that would be removed, if dry_run)."""
    root = root or settings.project_root
    removed = []
    for tier in EPHEMERAL_TIERS:
        tier_path = root / tier
        if not tier_path.exists():
            continue
        for entry in sorted(tier_path.iterdir()):
            removed.append(str(entry))
            if not dry_run:
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
    return removed
