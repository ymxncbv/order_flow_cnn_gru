"""Deterministic content hashing used for config revisions and artifact/version identifiers.

Every version id in this project (feature_version, label_version, dataset_version,
experiment_id, study_generation_id, config content_hash, job idempotency_key) is derived
from this module so that identical inputs always produce identical, comparable ids.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def content_hash(obj: Any) -> str:
    """Full-length hex SHA-256 of the canonical JSON form of obj."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def short_hash(obj: Any, length: int = 12) -> str:
    """Short hex prefix suitable for use in directory/partition names (e.g. feature_version=<hash>)."""
    return content_hash(obj)[:length]


def file_sha256(path: str, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file's bytes, streamed in chunks so large archives don't need to fit in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
