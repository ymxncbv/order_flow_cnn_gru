"""Milestone 5 review: staged experiment reports must be validated before publication, and
list_experiment_reports() must never surface an unpublished staging bundle or a corrupted one."""
import json

import pytest

from src.common.hashing import file_sha256
from src.models.baselines import (
    ALL_BASELINES,
    ARTIFACT_MANIFEST_FILENAME,
    EXPERIMENT_REPORT_FILENAME,
    ExperimentArtifactValidationError,
    _validate_experiment_staging,
    experiment_artifact_dir,
    list_experiment_reports,
)

ARTIFACT_ID = "expabc123"


def _base_report(**overrides):
    report = {
        "symbol": "TEST",
        "fold_id": 1,
        "artifact_id": ARTIFACT_ID,
        "fold_artifact_id": "fa",
        "feature_artifact_id": "xa",
        "class_order": ["DOWN", "NEUTRAL", "UP"],
        "model_config": {"profile_channels": 2},
        "training_config": {"learning_rate": 0.01},
        "seed": 11,
        "code_version": "v2",
        "segment_row_counts": {"fit": 10, "inner_calibration": 5, "outer_evaluation": 8},
        "baselines": [
            {"name": name, "kind": "no_skill", "seed": None,
             "outer_evaluation_metrics": {"n": 8}, "training_history": None,
             "fit_row_count": 10, "inner_row_count": 5, "outer_row_count": 8}
            for name in ALL_BASELINES
        ],
    }
    report.update(overrides)
    return report


def _write_staging(tmp_path, report):
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / EXPERIMENT_REPORT_FILENAME).write_text(json.dumps(report))
    return staging


def test_valid_report_passes(tmp_path):
    staging = _write_staging(tmp_path, _base_report())
    _validate_experiment_staging(staging, ARTIFACT_ID, len(ALL_BASELINES))  # must not raise


def test_artifact_id_mismatch_rejected(tmp_path):
    staging = _write_staging(tmp_path, _base_report(artifact_id="different"))
    with pytest.raises(ExperimentArtifactValidationError):
        _validate_experiment_staging(staging, ARTIFACT_ID, len(ALL_BASELINES))


def test_missing_model_config_rejected(tmp_path):
    staging = _write_staging(tmp_path, _base_report(model_config={}))
    with pytest.raises(ExperimentArtifactValidationError):
        _validate_experiment_staging(staging, ARTIFACT_ID, len(ALL_BASELINES))


def test_missing_baseline_rejected(tmp_path):
    report = _base_report()
    report["baselines"] = report["baselines"][:-1]  # drop one baseline
    staging = _write_staging(tmp_path, report)
    with pytest.raises(ExperimentArtifactValidationError):
        _validate_experiment_staging(staging, ARTIFACT_ID, len(ALL_BASELINES))


def test_outer_row_count_mismatch_rejected(tmp_path):
    report = _base_report()
    report["baselines"][0]["outer_evaluation_metrics"] = {"n": 999}
    staging = _write_staging(tmp_path, report)
    with pytest.raises(ExperimentArtifactValidationError):
        _validate_experiment_staging(staging, ARTIFACT_ID, len(ALL_BASELINES))


def _publish(tmp_path, symbol, artifact_id, report):
    final_dir = experiment_artifact_dir(tmp_path, symbol, artifact_id)
    final_dir.mkdir(parents=True)
    (final_dir / EXPERIMENT_REPORT_FILENAME).write_text(json.dumps(report))
    manifest = {"artifact_id": artifact_id,
                "files": {EXPERIMENT_REPORT_FILENAME: file_sha256(str(final_dir / EXPERIMENT_REPORT_FILENAME))}}
    (final_dir / ARTIFACT_MANIFEST_FILENAME).write_text(json.dumps(manifest))
    return final_dir


def test_list_reports_includes_valid_published_bundle(tmp_path):
    _publish(tmp_path, "TEST", ARTIFACT_ID, _base_report())
    reports = list_experiment_reports(tmp_path)
    assert len(reports) == 1
    assert reports[0]["artifact_id"] == ARTIFACT_ID


def test_list_reports_excludes_staging_directories(tmp_path):
    symbol_dir = tmp_path / "experiments" / "symbol=TEST"
    symbol_dir.mkdir(parents=True)
    staging = symbol_dir / f".staging-{ARTIFACT_ID}-run1"
    staging.mkdir()
    (staging / EXPERIMENT_REPORT_FILENAME).write_text(json.dumps(_base_report()))
    reports = list_experiment_reports(tmp_path)
    assert reports == []


def test_list_reports_excludes_corrupted_bundle(tmp_path):
    final_dir = _publish(tmp_path, "TEST", ARTIFACT_ID, _base_report())
    (final_dir / EXPERIMENT_REPORT_FILENAME).write_text(json.dumps(_base_report(seed=999)))  # tamper
    reports = list_experiment_reports(tmp_path)
    assert reports == []
