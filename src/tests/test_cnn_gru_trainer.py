import json
from dataclasses import asdict
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.common.hashing import file_sha256
from src.features.scalars import SCALAR_FEATURE_NAMES
from src.features.window_planner import FoldWindow
from src.labels.purged_folds import build_purged_fold
from src.models.cnn_gru_trainer import (
    STAGE_SEED_COUNTS,
    UNWEIGHTED,
    WEIGHTED,
    CNNGRUArtifactValidationError,
    InsufficientSeedsError,
    InsufficientTrainingDataError,
    InvalidStageError,
    compute_cnn_gru_artifact_id,
    estimate_cnn_gru_run,
    run_cnn_gru_experiment,
)

INTERVAL_MS = 300_000
T0 = 1_622_505_600_000
FIT_START = T0
FIT_END = T0 + 100 * INTERVAL_MS
INNER_END = T0 + 150 * INTERVAL_MS
OUTER_END = T0 + 200 * INTERVAL_MS
HOLDOUT_END = T0 + 250 * INTERVAL_MS

FOLD = FoldWindow(fold_id=1, fit_start_ms=FIT_START, fit_end_ms=FIT_END,
                   inner_calibration_start_ms=FIT_END, inner_calibration_end_ms=INNER_END,
                   outer_evaluation_start_ms=INNER_END, outer_evaluation_end_ms=OUTER_END)

FOOTPRINT_SHAPE = (2, 65)
CLASS_ORDER = ["DOWN", "NEUTRAL", "UP"]

MODEL_CONFIG = {
    "profile_channels": 2,
    "cnn": {
        "conv1_out": 4, "conv1_kernel": 5, "conv1_stride": 1,
        "conv2_out": 8, "conv2_kernel": 3, "conv2_stride": 2,
        "conv3_out": 8, "conv3_kernel": 3, "conv3_stride": 2,
        "adaptive_pool_width": 4, "embedding_size": 8,
        "activation": "GELU", "normalization": "GroupNorm",
    },
    "scalar_encoder": {"output_size": 8},
    "gru": {"hidden_size": 8, "layers": 1, "bidirectional": False},
    "latest_token_skip_connection": True,
    "head": {"hidden_size": 8, "dropout": 0.1, "output_classes": 3},
}
TRAINING_CONFIG = {
    "learning_rate": 0.01, "weight_decay": 0.0001, "maximum_epochs": 3,
    "early_stopping_patience": 2, "lr_reduce_factor": 0.5, "lr_reduce_patience": 1,
    "gradient_clip_norm": 1.0, "effective_batch_size": 32,
    "seeds": [11, 23, 37, 53, 71], "use_class_weights": True,
}


def _fake_candles(n=250):
    starts = np.array([T0 + k * INTERVAL_MS for k in range(n)], dtype=np.int64)
    return pa.table({
        "candle_start_ms": pa.array(starts, type=pa.int64()),
        "is_valid": pa.array([True] * n, type=pa.bool_()),
    })


def _make_label_artifact(tmp_path, horizon_candles=3):
    n = 250
    starts = np.array([T0 + k * INTERVAL_MS for k in range(n)], dtype=np.int64)
    ends = starts + INTERVAL_MS
    entry = ends + 1500
    label_end = entry + horizon_candles * INTERVAL_MS
    rng = np.random.default_rng(0)
    labels_table = pa.table({
        "decision_candle_start_ms": pa.array(starts, type=pa.int64()),
        "decision_time_ms": pa.array(ends, type=pa.int64()),
        "label": pa.array(rng.integers(0, 3, size=n).astype(np.int8), type=pa.int8()),
        "label_valid": pa.array([True] * n, type=pa.bool_()),
        "invalid_reason": pa.array([None] * n, type=pa.string()),
        "entry_reference_price": pa.array([100.0] * n, type=pa.float64()),
        "entry_reference_time_ms": pa.array(entry, type=pa.int64()),
        "entry_reference_agg_trade_id": pa.array(range(n), type=pa.int64()),
        "barrier_bps": pa.array([20.0] * n, type=pa.float64()),
        "upper_price": pa.array([100.2] * n, type=pa.float64()),
        "lower_price": pa.array([99.8] * n, type=pa.float64()),
        "time_barrier_ms": pa.array(label_end, type=pa.int64()),
        "first_hit_time_ms": pa.array([-1] * n, type=pa.int64()),
        "first_hit_agg_trade_id": pa.array([-1] * n, type=pa.int64()),
        "time_to_hit_ms": pa.array([-1] * n, type=pa.int64()),
        "label_end_time_ms": pa.array(label_end, type=pa.int64()),
        "max_favorable_excursion_bps": pa.array([5.0] * n, type=pa.float64()),
        "max_adverse_excursion_bps": pa.array([5.0] * n, type=pa.float64()),
        "return_at_time_barrier_bps": pa.array([0.0] * n, type=pa.float64()),
    })
    artifact_id = "testlabelart"
    label_dir = tmp_path / "labels" / "symbol=TEST" / f"artifact={artifact_id}"
    label_dir.mkdir(parents=True)
    pq.write_table(labels_table, label_dir / "labels.parquet")
    (label_dir / "label_config.json").write_text(json.dumps({
        "artifact_id": artifact_id, "label_config_hash": "abc",
        "symbol": "TEST", "range_start_ms": T0, "range_end_ms": HOLDOUT_END,
        "label_config": {"interval_ms": INTERVAL_MS},
        "decision_candle_count": n, "valid_label_count": n,
        "same_ms_opposite_barrier_count": 0,
    }))
    (label_dir / "artifact_manifest.json").write_text(json.dumps({
        "artifact_id": artifact_id,
        "files": {name: file_sha256(str(label_dir / name))
                  for name in ("labels.parquet", "label_config.json")},
    }))
    return artifact_id


def _build_fold_artifact(tmp_path, warmup=10):
    label_id = _make_label_artifact(tmp_path)
    with mock.patch("src.labels.purged_folds.load_candles_for_range", return_value=_fake_candles()):
        return build_purged_fold(
            "TEST", FOLD, OUTER_END, HOLDOUT_END, label_id,
            minimum_warmup_candles=warmup, interval_ms=INTERVAL_MS,
            labels_root=tmp_path / "labels", candles_root=tmp_path / "candles",
            datasets_root=tmp_path / "datasets", run_id="t",
        )


def _write_feature_artifact(tmp_path, artifact_id="featart1", n_candles=200,
                             fold_window=FOLD, seed=1):
    feature_dir = tmp_path / "features" / "symbol=TEST" / f"artifact={artifact_id}"
    feature_dir.mkdir(parents=True)
    starts = np.array([fold_window.fit_start_ms + k * INTERVAL_MS for k in range(n_candles)], dtype=np.int64)
    columns = {
        "candle_start_ms": pa.array(starts, type=pa.int64()),
        "is_valid": pa.array([True] * n_candles, type=pa.bool_()),
        "warmup_complete": pa.array([True] * n_candles, type=pa.bool_()),
        "zero_range_flag": pa.array([False] * n_candles, type=pa.bool_()),
    }
    rng = np.random.default_rng(seed)
    for name in SCALAR_FEATURE_NAMES:
        raw = rng.normal(size=n_candles)
        columns[name] = pa.array(raw, type=pa.float64())
        columns[f"{name}_scaled"] = pa.array(raw, type=pa.float64())
    scalars = pa.table(columns)
    pq.write_table(scalars, feature_dir / "scalars.parquet")

    footprints = rng.normal(size=(n_candles, *FOOTPRINT_SHAPE)).astype(np.float64)
    np.save(feature_dir / "footprints.npy", footprints)

    transform = {"symbol": "TEST", "fold_id": fold_window.fold_id, "artifact_id": artifact_id,
                 "fold_window": asdict(fold_window), "feature_version": "fv123",
                 "input_hashes": {"2021-06": {"candles_sha256": "abc", "bronze_sha256": "def"}}}
    (feature_dir / "feature_transform.json").write_text(json.dumps(transform))
    manifest = {"artifact_id": artifact_id, "files": {
        name: file_sha256(str(feature_dir / name))
        for name in ("scalars.parquet", "footprints.npy", "feature_transform.json")
    }}
    (feature_dir / "artifact_manifest.json").write_text(json.dumps(manifest))
    return feature_dir


def _make_artifacts(tmp_path):
    fold_result = _build_fold_artifact(tmp_path)
    _write_feature_artifact(tmp_path)
    return fold_result


def _run(tmp_path, fold_result, stage="smoke", sequence_length=4, **overrides):
    return run_cnn_gru_experiment(
        "TEST", fold_result.artifact_id, "featart1", CLASS_ORDER, sequence_length,
        MODEL_CONFIG, {**TRAINING_CONFIG, **overrides}, stage,
        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
        reports_root=tmp_path / "reports", run_id="t",
    )


def test_smoke_stage_runs_both_variants_one_seed_each(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    result = _run(tmp_path, fold_result, stage="smoke")
    assert set(result.seed_runs.keys()) == {UNWEIGHTED, WEIGHTED}
    for variant, runs in result.seed_runs.items():
        assert len(runs) == STAGE_SEED_COUNTS["smoke"] == 1


def test_unweighted_only_when_use_class_weights_false(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    result = _run(tmp_path, fold_result, stage="smoke", use_class_weights=False)
    assert set(result.seed_runs.keys()) == {UNWEIGHTED}


def test_screening_stage_uses_three_seeds(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    result = _run(tmp_path, fold_result, stage="screening")
    for runs in result.seed_runs.values():
        assert len(runs) == 3
        assert [r.seed for r in runs] == TRAINING_CONFIG["seeds"][:3]


def test_invalid_stage_rejected(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    with pytest.raises(InvalidStageError):
        _run(tmp_path, fold_result, stage="not_a_real_stage")


def test_aggregate_median_best_worst_std_present_for_multi_seed(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    result = _run(tmp_path, fold_result, stage="screening")
    for variant, agg in result.aggregates.items():
        assert "balanced_accuracy" in agg
        for stat in ("median", "best", "worst", "std", "n_seeds"):
            assert stat in agg["balanced_accuracy"]
        assert agg["balanced_accuracy"]["n_seeds"] == 3


def test_reproducibility_record_has_required_fields(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    result = _run(tmp_path, fold_result, stage="smoke")
    repro = result.seed_runs[UNWEIGHTED][0].reproducibility_record
    for field in ("git_commit", "framework_version", "cuda_available", "hardware_identifier",
                  "training_started_at", "training_finished_at", "best_epoch",
                  "model_checksum", "random_seed", "fold_artifact_id", "feature_artifact_id",
                  "label_artifact_id", "raw_data_and_archive_hashes"):
        assert field in repro
    assert repro["framework_version"]  # torch version string, non-empty
    assert repro["fold_artifact_id"] == fold_result.artifact_id


def test_calibration_fit_only_on_inner_reflected_in_report(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    result = _run(tmp_path, fold_result, stage="smoke")
    run = result.seed_runs[UNWEIGHTED][0]
    assert run.temperature > 0
    assert "n" in run.outer_evaluation_metrics_raw
    assert "n" in run.outer_evaluation_metrics_calibrated
    assert run.outer_evaluation_metrics_raw["n"] == run.outer_evaluation_metrics_calibrated["n"]


def test_idempotent_rebuild_reuses_artifact(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    first = _run(tmp_path, fold_result, stage="smoke")
    second = _run(tmp_path, fold_result, stage="smoke")
    assert second.reused_existing
    assert second.artifact_id == first.artifact_id


def test_artifact_id_changes_with_stage_and_sequence_length(tmp_path):
    id_a = compute_cnn_gru_artifact_id("fa", "xa", CLASS_ORDER, 8, MODEL_CONFIG, TRAINING_CONFIG,
                                        "smoke", "v1")
    id_b = compute_cnn_gru_artifact_id("fa", "xa", CLASS_ORDER, 16, MODEL_CONFIG, TRAINING_CONFIG,
                                        "smoke", "v1")
    id_c = compute_cnn_gru_artifact_id("fa", "xa", CLASS_ORDER, 8, MODEL_CONFIG, TRAINING_CONFIG,
                                        "screening", "v1")
    assert len({id_a, id_b, id_c}) == 3


def test_insufficient_data_raises_for_impossible_sequence_length(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    with pytest.raises(InsufficientTrainingDataError):
        _run(tmp_path, fold_result, stage="smoke", sequence_length=10_000)


def test_corrupted_checkpoint_detected_by_staging_validation(tmp_path):
    from src.models import cnn_gru_trainer as mod

    fold_result = _make_artifacts(tmp_path)
    real_validate = mod._validate_cnn_gru_staging

    def sabotage(staging, artifact_id, variants, expected_seed_count):
        # tamper with a checkpoint AFTER the report/manifest describe it, before validation
        ckpt = next(staging.glob("model_seed_*.pt"))
        ckpt.write_bytes(b"corrupted")
        return real_validate(staging, artifact_id, variants, expected_seed_count)

    with mock.patch.object(mod, "_validate_cnn_gru_staging", side_effect=sabotage):
        with pytest.raises(CNNGRUArtifactValidationError):
            _run(tmp_path, fold_result, stage="smoke")


def test_estimate_does_not_touch_disk(tmp_path):
    estimate = estimate_cnn_gru_run("confirmation", 32, MODEL_CONFIG, TRAINING_CONFIG)
    assert estimate["seed_count"] == 5
    assert estimate["variant_count"] == 2
    assert estimate["total_training_runs"] == 10
    assert estimate["estimated_total_checkpoint_bytes"] > 0


def test_estimate_invalid_stage_rejected():
    with pytest.raises(InvalidStageError):
        estimate_cnn_gru_run("not_a_real_stage", 32, MODEL_CONFIG, TRAINING_CONFIG)


# ------------------------------- Milestone 6 review fixes ---------------------------------

def test_artifact_id_changes_with_reject_invalid_candles_flag():
    id_true = compute_cnn_gru_artifact_id("fa", "xa", CLASS_ORDER, 8, MODEL_CONFIG,
                                           TRAINING_CONFIG, "smoke", "v1",
                                           reject_sequences_with_invalid_candles=True)
    id_false = compute_cnn_gru_artifact_id("fa", "xa", CLASS_ORDER, 8, MODEL_CONFIG,
                                            TRAINING_CONFIG, "smoke", "v1",
                                            reject_sequences_with_invalid_candles=False)
    assert id_true != id_false


def test_screening_stage_rejects_insufficient_configured_seeds(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    with pytest.raises(InsufficientSeedsError):
        _run(tmp_path, fold_result, stage="screening", seeds=[11, 23])  # needs >= 3


def test_confirmation_stage_rejects_insufficient_configured_seeds(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    with pytest.raises(InsufficientSeedsError):
        _run(tmp_path, fold_result, stage="confirmation", seeds=[11, 23, 37])  # needs >= 5


def test_smoke_stage_accepts_minimal_single_seed_config(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    result = _run(tmp_path, fold_result, stage="smoke", seeds=[11])
    assert len(result.seed_runs[UNWEIGHTED]) == 1


def test_reproducibility_record_reports_device_and_mixed_precision(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    result = _run(tmp_path, fold_result, stage="smoke")
    repro = result.seed_runs[UNWEIGHTED][0].reproducibility_record
    assert repro["device"] == "cpu"
    assert repro["mixed_precision_requested"] is False  # TRAINING_CONFIG doesn't request it
    assert repro["mixed_precision_used"] is False


def test_reject_invalid_candles_flag_persisted_in_report(tmp_path):
    fold_result = _make_artifacts(tmp_path)
    result = _run(tmp_path, fold_result, stage="smoke")
    report_path = (tmp_path / "reports" / "cnn_gru" / "symbol=TEST"
                   / f"artifact={result.artifact_id}" / "cnn_gru_report.json")
    report = json.loads(report_path.read_text())
    assert report["reject_sequences_with_invalid_candles"] is True
