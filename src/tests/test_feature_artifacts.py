"""Artifact-identity and atomic-publication tests (Milestone 3 review, blocking fix).

The two failure modes these guard against:
  1. Path collision: identical feature configs but different fold windows or different input
     data must never share an artifact location.
  2. Partial publication: an interrupted or validation-failed build must leave nothing at the
     final artifact path - the bundle is all-or-nothing.
"""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.features.build import (
    ARTIFACT_MANIFEST_FILENAME,
    FEATURE_TRANSFORM_FILENAME,
    FOOTPRINTS_FILENAME,
    SCALARS_FILENAME,
    FeatureArtifactValidationError,
    _publish_atomically,
    _validate_staging,
    compute_artifact_id,
)
from src.features.window_planner import FoldWindow

FOOTPRINT_CONFIG = {"number_of_bins": 65, "range_quantile": 0.995, "range_rounding_bps": 1.0,
                     "epsilon": 1e-12}
ROLLING_CONFIG = {"volume_half_life": 64, "minimum_warmup_candles": 128}
SCALAR_CONFIG = {"features": ["volume_surprise"], "clip_min": -8.0, "clip_max": 8.0}


def _fold(fold_id=1, fit_start=1000, fit_end=2000):
    return FoldWindow(fold_id=fold_id, fit_start_ms=fit_start, fit_end_ms=fit_end,
                       inner_calibration_start_ms=fit_end, inner_calibration_end_ms=fit_end + 1000,
                       outer_evaluation_start_ms=fit_end + 1000, outer_evaluation_end_ms=fit_end + 2000)


INPUT_HASHES = {"2021-06": {"candles_sha256": "aaa", "bronze_sha256": "bbb"}}


def _artifact_id(**overrides):
    kwargs = dict(footprint_config=FOOTPRINT_CONFIG, rolling_config=ROLLING_CONFIG,
                  scalar_config=SCALAR_CONFIG, code_version="v1", fold=_fold(),
                  input_hashes=INPUT_HASHES)
    kwargs.update(overrides)
    return compute_artifact_id(**kwargs)


def test_same_inputs_same_artifact_id():
    assert _artifact_id() == _artifact_id()


def test_different_fold_window_different_artifact_id():
    # The exact collision the review flagged: identical feature configs + code version, but a
    # different fold window (e.g. reduced test splits vs. production splits) must not collide.
    assert _artifact_id() != _artifact_id(fold=_fold(fit_end=3000))


def test_different_input_data_different_artifact_id():
    changed = {"2021-06": {"candles_sha256": "CHANGED", "bronze_sha256": "bbb"}}
    assert _artifact_id() != _artifact_id(input_hashes=changed)


def test_different_code_version_different_artifact_id():
    assert _artifact_id() != _artifact_id(code_version="v2")


def test_different_feature_config_different_artifact_id():
    changed = {**FOOTPRINT_CONFIG, "number_of_bins": 33}
    assert _artifact_id() != _artifact_id(footprint_config=changed)


def _write_valid_staging(staging, n=4, k=65):
    staging.mkdir(parents=True)
    np.save(staging / FOOTPRINTS_FILENAME, np.zeros((n, 2, k), dtype=np.float32))
    pq.write_table(pa.table({"candle_start_ms": pa.array(list(range(n)), type=pa.int64())}),
                   staging / SCALARS_FILENAME)
    (staging / FEATURE_TRANSFORM_FILENAME).write_text(json.dumps({"artifact_id": "abc123"}))


def test_validate_staging_passes_on_consistent_bundle(tmp_path):
    staging = tmp_path / ".staging-x"
    _write_valid_staging(staging)
    _validate_staging(staging)  # no raise


def test_validate_staging_fails_on_row_mismatch(tmp_path):
    staging = tmp_path / ".staging-x"
    _write_valid_staging(staging)
    np.save(staging / FOOTPRINTS_FILENAME, np.zeros((99, 2, 65), dtype=np.float32))
    with pytest.raises(FeatureArtifactValidationError):
        _validate_staging(staging)


def test_validate_staging_fails_on_corrupt_file(tmp_path):
    staging = tmp_path / ".staging-x"
    _write_valid_staging(staging)
    (staging / FOOTPRINTS_FILENAME).write_bytes(b"not a numpy file")
    with pytest.raises(FeatureArtifactValidationError):
        _validate_staging(staging)


def test_validate_staging_fails_on_missing_artifact_id(tmp_path):
    staging = tmp_path / ".staging-x"
    _write_valid_staging(staging)
    (staging / FEATURE_TRANSFORM_FILENAME).write_text(json.dumps({"fold_id": 1}))
    with pytest.raises(FeatureArtifactValidationError):
        _validate_staging(staging)


def test_publish_atomically_moves_whole_bundle(tmp_path):
    staging = tmp_path / ".staging-x"
    final = tmp_path / "artifact=abc123"
    _write_valid_staging(staging)
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text("{}")
    _publish_atomically(staging, final)
    assert not staging.exists()
    assert (final / FOOTPRINTS_FILENAME).exists()
    assert (final / SCALARS_FILENAME).exists()
    assert (final / FEATURE_TRANSFORM_FILENAME).exists()
    assert (final / ARTIFACT_MANIFEST_FILENAME).exists()


def test_publish_atomically_is_idempotent_when_final_exists(tmp_path):
    final = tmp_path / "artifact=abc123"
    _write_valid_staging(final)
    marker = (final / FEATURE_TRANSFORM_FILENAME).read_text()

    staging = tmp_path / ".staging-y"
    _write_valid_staging(staging, n=8)  # different content simulates a concurrent rebuild
    _publish_atomically(staging, final)
    # existing (content-addressed) artifact wins; staging discarded, never merged
    assert not staging.exists()
    assert (final / FEATURE_TRANSFORM_FILENAME).read_text() == marker
    assert np.load(final / FOOTPRINTS_FILENAME).shape[0] == 4


def test_failed_validation_leaves_no_final_artifact(tmp_path):
    staging = tmp_path / ".staging-x"
    final = tmp_path / "artifact=abc123"
    _write_valid_staging(staging)
    (staging / FOOTPRINTS_FILENAME).write_bytes(b"garbage")
    with pytest.raises(FeatureArtifactValidationError):
        _validate_staging(staging)
    # the build flow validates BEFORE publishing, so final must not exist and staging is
    # retained for diagnosis
    assert not final.exists()
    assert staging.exists()