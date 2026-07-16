import numpy as np
import pytest
import torch

from src.models.baselines import (
    ALL_BASELINES,
    InsufficientBaselineDataError,
    OneCandleCNN,
    OneCandleMLP,
    _derived_seed,
    compute_experiment_artifact_id,
    run_baselines,
)
from src.models.dataset import AssembledDataset, AssembledSegment
from src.labels.purged_folds import SEGMENT_FIT, SEGMENT_INNER, SEGMENT_OUTER

CLASS_ORDER = ["DOWN", "NEUTRAL", "UP"]
NUM_SCALARS = 16
FOOTPRINT_SHAPE = (2, 65)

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
    "head": {"hidden_size": 8, "dropout": 0.1, "output_classes": 3},
}
TRAINING_CONFIG = {
    "learning_rate": 0.01, "weight_decay": 0.0001, "maximum_epochs": 3,
    "early_stopping_patience": 2, "lr_reduce_factor": 0.5, "lr_reduce_patience": 1,
    "gradient_clip_norm": 1.0, "effective_batch_size": 32,
}


def _make_segment(seg_name, n, rng, class_bias=None):
    if class_bias is None:
        labels = rng.integers(0, 3, size=n).astype(np.int8)
    else:
        labels = np.full(n, class_bias, dtype=np.int8)
    return AssembledSegment(
        segment=seg_name,
        candle_start_ms=np.arange(n, dtype=np.int64),
        decision_time_ms=np.arange(n, dtype=np.int64),
        scalar_raw=rng.normal(size=(n, NUM_SCALARS)),
        scalar_scaled=rng.normal(size=(n, NUM_SCALARS)),
        footprint=rng.normal(size=(n, *FOOTPRINT_SHAPE)),
        label=labels,
    )


def _make_assembled(rng, n_fit=120, n_inner=60, n_outer=60, outer_labels=None):
    fit = _make_segment(SEGMENT_FIT, n_fit, rng)
    # Skew fit's class distribution so the majority-class baseline is meaningfully tested.
    fit.label[:] = rng.choice([0, 1, 1, 1, 2], size=n_fit)
    inner = _make_segment(SEGMENT_INNER, n_inner, rng)
    outer = _make_segment(SEGMENT_OUTER, n_outer, rng)
    if outer_labels is not None:
        outer.label[:] = outer_labels
    return AssembledDataset(
        symbol="TEST", fold_id=1, fold_artifact_id="fa", feature_artifact_id="xa",
        class_order=CLASS_ORDER, scalar_feature_names=[f"s{i}" for i in range(NUM_SCALARS)],
        footprint_shape=FOOTPRINT_SHAPE,
        segments={SEGMENT_FIT: fit, SEGMENT_INNER: inner, SEGMENT_OUTER: outer},
    )


def test_all_seven_baselines_run_and_report_outer_only():
    rng = np.random.default_rng(42)
    assembled = _make_assembled(rng)
    reports = run_baselines(assembled, MODEL_CONFIG, TRAINING_CONFIG, seed=11)
    names = [r.name for r in reports]
    assert names == list(ALL_BASELINES)
    for r in reports:
        assert r.outer_evaluation_metrics["n"] == 60
        assert r.outer_row_count == 60
        assert r.fit_row_count == 120
        assert r.inner_row_count == 60


def test_majority_class_baseline_accuracy_matches_actual_outer_frequency():
    # Milestone plan's explicit verification bullet: majority-class baseline accuracy must
    # equal the ACTUAL outer-evaluation class frequency of the fit-segment's majority class,
    # not 1/3 (three classes do not imply a 33% baseline unless exactly balanced - 22.1).
    rng = np.random.default_rng(7)
    n_outer = 200
    # Outer labels: 70% NEUTRAL(1), 20% DOWN(0), 10% UP(2) - fit is also NEUTRAL-majority.
    outer_labels = np.array([1] * 140 + [0] * 40 + [2] * 20, dtype=np.int8)
    rng.shuffle(outer_labels)
    assembled = _make_assembled(rng, n_outer=n_outer, outer_labels=outer_labels)
    # Force fit's majority class to be NEUTRAL deterministically.
    assembled.segments[SEGMENT_FIT].label[:] = 1
    assembled.segments[SEGMENT_FIT].label[0] = 0  # not unanimous, still majority=NEUTRAL

    reports = run_baselines(assembled, MODEL_CONFIG, TRAINING_CONFIG, seed=11)
    majority_report = next(r for r in reports if r.name == "no_skill_majority_class")
    expected_accuracy = float(np.mean(outer_labels == 1))
    assert np.isclose(majority_report.outer_evaluation_metrics["accuracy"], expected_accuracy)
    assert not np.isclose(expected_accuracy, 1 / 3, atol=0.02)  # not a coincidental 33%


def test_no_skill_and_linear_baselines_never_consume_inner_labels():
    # No-skill and linear baselines are documented as fit+outer only - scrambling inner's
    # labels must not change their outer-evaluation metrics at all.
    rng = np.random.default_rng(3)
    assembled_a = _make_assembled(rng)
    assembled_b = _make_assembled(np.random.default_rng(3))
    assembled_b.segments[SEGMENT_INNER].label[:] = (assembled_b.segments[SEGMENT_INNER].label + 1) % 3

    reports_a = run_baselines(assembled_a, MODEL_CONFIG, TRAINING_CONFIG, seed=11)
    reports_b = run_baselines(assembled_b, MODEL_CONFIG, TRAINING_CONFIG, seed=11)
    for ra, rb in zip(reports_a, reports_b):
        if ra.kind in ("no_skill", "linear"):
            assert ra.outer_evaluation_metrics["accuracy"] == rb.outer_evaluation_metrics["accuracy"]
            assert ra.outer_evaluation_metrics["multiclass_log_loss"] == pytest.approx(
                rb.outer_evaluation_metrics["multiclass_log_loss"])


def test_neural_baselines_have_training_history_distinct_from_outer_metrics():
    rng = np.random.default_rng(9)
    assembled = _make_assembled(rng)
    reports = run_baselines(assembled, MODEL_CONFIG, TRAINING_CONFIG, seed=11)
    neural = [r for r in reports if r.kind == "neural"]
    assert len(neural) == 2
    for r in neural:
        assert r.training_history is not None
        assert len(r.training_history) >= 1
        assert "inner_calibration_loss" in r.training_history[0]
        assert "outer_evaluation_loss" not in r.training_history[0]


def test_empty_segment_raises_insufficient_data_error():
    rng = np.random.default_rng(1)
    assembled = _make_assembled(rng, n_inner=0)
    with pytest.raises(InsufficientBaselineDataError):
        run_baselines(assembled, MODEL_CONFIG, TRAINING_CONFIG, seed=11)


# ------------------------------- Milestone 5 review fixes ---------------------------------

def test_artifact_id_changes_with_model_config():
    id_a = compute_experiment_artifact_id("fa", "xa", CLASS_ORDER, MODEL_CONFIG, TRAINING_CONFIG,
                                           seed=11, code_version="v2")
    other_model_config = {**MODEL_CONFIG, "head": {**MODEL_CONFIG["head"], "hidden_size": 999}}
    id_b = compute_experiment_artifact_id("fa", "xa", CLASS_ORDER, other_model_config, TRAINING_CONFIG,
                                           seed=11, code_version="v2")
    assert id_a != id_b


def test_artifact_id_changes_with_training_config():
    id_a = compute_experiment_artifact_id("fa", "xa", CLASS_ORDER, MODEL_CONFIG, TRAINING_CONFIG,
                                           seed=11, code_version="v2")
    other_training_config = {**TRAINING_CONFIG, "learning_rate": 0.5}
    id_b = compute_experiment_artifact_id("fa", "xa", CLASS_ORDER, MODEL_CONFIG, other_training_config,
                                           seed=11, code_version="v2")
    assert id_a != id_b


def test_derived_seeds_differ_between_models_and_are_deterministic():
    a = _derived_seed(11, "one_candle_mlp")
    b = _derived_seed(11, "one_candle_cnn")
    assert a != b
    assert a == _derived_seed(11, "one_candle_mlp")  # deterministic re-derivation
    assert _derived_seed(23, "one_candle_mlp") != a  # different base seed -> different derived


def test_neural_model_initialization_is_reproducible_before_training():
    # Seeding must happen BEFORE model construction (M5 review, blocking fix 2) - verify the
    # exact reproduction contract run_baselines() relies on: same derived seed -> identical
    # initial weights, independent of any training that follows.
    seed = _derived_seed(11, "one_candle_mlp")
    torch.manual_seed(seed)
    m1 = OneCandleMLP(NUM_SCALARS, FOOTPRINT_SHAPE, hidden_size=8, dropout=0.1, output_classes=3)
    torch.manual_seed(seed)
    m2 = OneCandleMLP(NUM_SCALARS, FOOTPRINT_SHAPE, hidden_size=8, dropout=0.1, output_classes=3)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)


def test_mlp_and_cnn_do_not_share_initialization():
    rng = np.random.default_rng(5)
    assembled = _make_assembled(rng)
    reports = run_baselines(assembled, MODEL_CONFIG, TRAINING_CONFIG, seed=11)
    neural = {r.name: r for r in reports if r.kind == "neural"}
    assert neural["one_candle_mlp"].seed != neural["one_candle_cnn"].seed

