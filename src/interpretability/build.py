"""Orchestration entry point for the model-interpretability tooling (ablation.py,
partial_dependence.py) - same staging/validate/publish discipline as every other artifact in
this project, content-addressed by exactly the inputs that determine its content, so a repeated
identical request is a free, idempotent no-op.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Callable

from src.common.artifacts import (
    STAGING_PREFIX,
    clear_orphan_staging,
    ensure_valid_bundle_or_quarantine,
    publish_atomically,
    staging_dir_for,
)
from src.common.hashing import file_sha256, short_hash
from src.common.paths import DATASETS_ROOT, FEATURES_ROOT, REPORTS_ROOT
from src.features.scalars import SCALAR_FEATURE_NAMES
from src.interpretability.ablation import compute_scalar_feature_ablation, compute_timestep_ablation
from src.interpretability.common import load_outer_segment_and_checkpoint
from src.interpretability.partial_dependence import compute_partial_dependence

INTERPRETABILITY_REPORT_FILENAME = "interpretability_report.json"
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"
CODE_VERSION = "v1"


def compute_interpretability_artifact_id(
    symbol: str, fold_artifact_id: str, feature_artifact_id: str, cnn_gru_artifact_id: str,
    variant: str, seed: int, sequence_length: int, code_version: str = CODE_VERSION,
) -> str:
    return short_hash({
        "symbol": symbol, "fold_artifact_id": fold_artifact_id,
        "feature_artifact_id": feature_artifact_id, "cnn_gru_artifact_id": cnn_gru_artifact_id,
        "variant": variant, "seed": seed, "sequence_length": sequence_length,
        "code_version": code_version,
    })


def interpretability_artifact_dir(reports_root: Path, symbol: str, artifact_id: str) -> Path:
    return reports_root / "interpretability" / f"symbol={symbol}" / f"artifact={artifact_id}"


def run_interpretability(
    symbol: str, fold_artifact_id: str, feature_artifact_id: str, cnn_gru_artifact_id: str,
    variant: str, seed: int, sequence_length: int, class_order: list[str], *,
    code_version: str = CODE_VERSION,
    datasets_root: Path = DATASETS_ROOT, features_root: Path = FEATURES_ROOT,
    reports_root: Path = REPORTS_ROOT, run_id: str | None = None,
    progress_cb: Callable[[str, int, int | None], None] | None = None,
) -> dict:
    def report_stage(stage: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, 0, None)

    artifact_id = compute_interpretability_artifact_id(
        symbol, fold_artifact_id, feature_artifact_id, cnn_gru_artifact_id, variant, seed,
        sequence_length, code_version)
    final_dir = interpretability_artifact_dir(reports_root, symbol, artifact_id)
    if ensure_valid_bundle_or_quarantine(final_dir, artifact_id):
        report_stage("done")
        return json.loads((final_dir / INTERPRETABILITY_REPORT_FILENAME).read_text())

    report_stage("loading_checkpoint_and_outer_segment")
    segment, checkpoint = load_outer_segment_and_checkpoint(
        symbol, fold_artifact_id, feature_artifact_id, cnn_gru_artifact_id, variant, seed,
        sequence_length, class_order, datasets_root=datasets_root, features_root=features_root,
        reports_root=reports_root,
    )
    temperature = checkpoint.run["temperature"]

    report_stage("scalar_feature_ablation")
    scalar_ablation = compute_scalar_feature_ablation(segment, checkpoint.model, temperature,
                                                        class_order)

    report_stage("timestep_ablation")
    timestep_ablation = compute_timestep_ablation(segment, checkpoint.model, temperature,
                                                    class_order)

    report_stage("partial_dependence")
    pdp_by_feature = {
        name: compute_partial_dependence(segment, checkpoint.model, temperature, class_order, name)
        for name in SCALAR_FEATURE_NAMES
    }

    record = {
        "symbol": symbol, "artifact_id": artifact_id, "code_version": code_version,
        "fold_artifact_id": fold_artifact_id, "feature_artifact_id": feature_artifact_id,
        "cnn_gru_artifact_id": cnn_gru_artifact_id, "variant": variant, "seed": seed,
        "sequence_length": sequence_length, "class_order": class_order,
        "n_outer_samples": segment.n, "temperature": temperature,
        "scalar_feature_ablation": scalar_ablation,
        "timestep_ablation": timestep_ablation,
        "partial_dependence": pdp_by_feature,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    report_stage("staging")
    parent_dir = final_dir.parent
    clear_orphan_staging(parent_dir, artifact_id)
    staging = staging_dir_for(parent_dir, artifact_id, run_id)
    staging.mkdir(parents=True)
    (staging / INTERPRETABILITY_REPORT_FILENAME).write_text(
        json.dumps(record, indent=2, sort_keys=True, default=str))

    bundle_manifest = {
        "artifact_id": artifact_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": {
            INTERPRETABILITY_REPORT_FILENAME:
                file_sha256(str(staging / INTERPRETABILITY_REPORT_FILENAME)),
        },
    }
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text(
        json.dumps(bundle_manifest, indent=2, sort_keys=True))

    report_stage("publishing")
    publish_atomically(staging, final_dir)

    report_stage("done")
    return record


def list_interpretability_reports(reports_root: Path = REPORTS_ROOT) -> list[dict]:
    reports = []
    root = reports_root / "interpretability"
    if not root.exists():
        return reports
    for path in root.rglob(INTERPRETABILITY_REPORT_FILENAME):
        if STAGING_PREFIX in str(path):
            continue
        reports.append(json.loads(path.read_text()))
    return reports
