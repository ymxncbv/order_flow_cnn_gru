"""Shared artifact-bundle publication (Milestone 3 review, blocking fix - generalized here for
reuse by every artifact-producing milestone: features, labels, sample indexes, models...).

Contract: the producer writes its complete bundle into a staging directory, validates it with
its own artifact-type-specific checks, writes a manifest of per-file hashes, and then calls
publish_atomically() - a single directory rename, so a crash at any earlier point leaves
nothing at the final path. Artifact directories are content-addressed by the producer, so an
already-existing final directory holds identical content by construction and always wins.
"""
from __future__ import annotations

import shutil
from pathlib import Path

STAGING_PREFIX = ".staging-"


def publish_atomically(staging: Path, final_dir: Path) -> None:
    """Single atomic rename of a whole validated bundle (FR-A step 10, applied to a
    directory). If the final directory already exists, the content-addressed artifact id
    guarantees it holds identical content - the staging copy is discarded, never merged."""
    if final_dir.exists():
        shutil.rmtree(staging)
        return
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    staging.replace(final_dir)


def clear_orphan_staging(parent_dir: Path, artifact_id: str) -> None:
    """Remove unvalidated leftovers of crashed earlier attempts for the same artifact -
    content-addressing makes rebuilding them free, and their contents are untrusted."""
    if not parent_dir.exists():
        return
    for orphan in parent_dir.glob(f"{STAGING_PREFIX}{artifact_id}-*"):
        shutil.rmtree(orphan, ignore_errors=True)


def staging_dir_for(parent_dir: Path, artifact_id: str, run_id: str | None) -> Path:
    return parent_dir / f"{STAGING_PREFIX}{artifact_id}-{run_id or 'local'}"


ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"
QUARANTINE_PREFIX = ".quarantine-"


def verify_bundle(final_dir: Path, expected_artifact_id: str | None = None) -> bool:
    """Existence is not validation (Milestone 4 review, blocking fix 4): a published bundle is
    trustworthy only if its manifest exists, every declared file exists, every recomputed
    SHA256 matches, and (when given) the manifest's artifact_id matches expectations."""
    import json

    from src.common.hashing import file_sha256

    manifest_path = final_dir / ARTIFACT_MANIFEST_FILENAME
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    if expected_artifact_id is not None and manifest.get("artifact_id") != expected_artifact_id:
        return False
    files = manifest.get("files", {})
    if not files:
        return False
    for name, expected_sha in files.items():
        path = final_dir / name
        if not path.exists() or file_sha256(str(path)) != expected_sha:
            return False
    return True


def ensure_valid_bundle_or_quarantine(final_dir: Path, expected_artifact_id: str) -> bool:
    """Returns True iff a valid bundle exists at final_dir. An existing-but-invalid bundle is
    moved aside to a quarantine directory (preserved for diagnosis, out of the artifact
    namespace) so the caller can rebuild from source artifacts under the same artifact_id."""
    import datetime as dt

    if not final_dir.exists():
        return False
    if verify_bundle(final_dir, expected_artifact_id):
        return True
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    quarantine = final_dir.parent / f"{QUARANTINE_PREFIX}{expected_artifact_id}-{stamp}"
    final_dir.replace(quarantine)
    return False
