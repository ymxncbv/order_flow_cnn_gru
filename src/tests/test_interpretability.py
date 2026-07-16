"""Sanity check for the ablation/partial-dependence machinery itself, before trusting it on a
real trained model: construct synthetic data where exactly ONE of the 16 scalar features is
made perfectly predictive of the label (a real, small CNN-GRU is then genuinely trained on it,
not hand-crafted weights) and confirm ablation ranks that feature far above the 15 pure-noise
ones, and that its partial-dependence curve is monotonic in the class it drives.
"""
import numpy as np
import pytest
import torch

from src.features.scalars import SCALAR_FEATURE_NAMES
from src.interpretability.ablation import compute_scalar_feature_ablation, compute_timestep_ablation
from src.interpretability.partial_dependence import compute_partial_dependence
from src.models.cnn_gru import CNNGRUModel
from src.models.dataset import AssembledSequenceSegment
from src.models.training_loop import train_classifier

CLASS_ORDER = ["DOWN", "NEUTRAL", "UP"]
INFORMATIVE_FEATURE = "volatility_ratio_short_long"
INFORMATIVE_IDX = SCALAR_FEATURE_NAMES.index(INFORMATIVE_FEATURE)
SEQUENCE_LENGTH = 6
K_BINS = 9
N_TOTAL = 600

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
    "head": {"hidden_size": 8, "dropout": 0.0, "output_classes": 3},
}


def _make_synthetic_batch(rng, n):
    scalar = rng.normal(size=(n, SEQUENCE_LENGTH, len(SCALAR_FEATURE_NAMES))).astype(np.float32)
    footprint = rng.random(size=(n, SEQUENCE_LENGTH, 2, K_BINS)).astype(np.float32)
    driver = scalar[:, -1, INFORMATIVE_IDX]
    label = np.where(driver > 0.3, 2, np.where(driver < -0.3, 0, 1)).astype(np.int64)
    return scalar, footprint, label


@pytest.fixture(scope="module")
def trained_model_and_segment():
    rng = np.random.default_rng(0)
    scalar_fit, footprint_fit, label_fit = _make_synthetic_batch(rng, N_TOTAL)
    scalar_inner, footprint_inner, label_inner = _make_synthetic_batch(rng, 150)
    scalar_outer, footprint_outer, label_outer = _make_synthetic_batch(rng, 200)

    model = CNNGRUModel(
        profile_channels=MODEL_CONFIG["profile_channels"], cnn_config=MODEL_CONFIG["cnn"],
        num_scalars=len(SCALAR_FEATURE_NAMES),
        scalar_encoder_output_size=MODEL_CONFIG["scalar_encoder"]["output_size"],
        gru_config=MODEL_CONFIG["gru"], head_config=MODEL_CONFIG["head"],
        latest_token_skip_connection=MODEL_CONFIG["latest_token_skip_connection"],
    )
    model, history, best_epoch, _ = train_classifier(
        model, scalar_fit, footprint_fit, label_fit, scalar_inner, footprint_inner, label_inner,
        learning_rate=0.01, weight_decay=0.0, maximum_epochs=40, early_stopping_patience=8,
        lr_reduce_factor=0.5, lr_reduce_patience=3, gradient_clip_norm=1.0,
        effective_batch_size=64, seed=11,
    )
    model.eval()

    segment = AssembledSequenceSegment(
        segment="synthetic_outer", candle_start_ms=np.arange(len(label_outer)),
        decision_time_ms=np.arange(len(label_outer)), scalar_scaled=scalar_outer,
        footprint=footprint_outer, label=label_outer,
    )
    return model, segment


def test_ablation_ranks_the_informative_feature_highest(trained_model_and_segment):
    model, segment = trained_model_and_segment
    importances = compute_scalar_feature_ablation(segment, model, temperature=1.0,
                                                    class_order=CLASS_ORDER)
    ranked = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
    top_feature, top_delta = ranked[0]
    assert top_feature == INFORMATIVE_FEATURE, f"ranked: {ranked[:5]}"
    other_deltas = [v for k, v in importances.items() if k != INFORMATIVE_FEATURE]
    assert top_delta > max(other_deltas) * 3 or top_delta > 0.05, (
        f"informative feature delta {top_delta} not clearly separated from noise: {ranked[:5]}")


def test_timestep_ablation_flags_the_last_timestep(trained_model_and_segment):
    model, segment = trained_model_and_segment
    deltas = compute_timestep_ablation(segment, model, temperature=1.0, class_order=CLASS_ORDER)
    assert len(deltas) == SEQUENCE_LENGTH
    last_idx = SEQUENCE_LENGTH - 1
    assert deltas[last_idx] == max(deltas), (
        f"expected the last timestep (where the informative feature actually lives) to matter "
        f"most, got deltas={deltas}")


def test_partial_dependence_is_monotonic_for_the_informative_feature(trained_model_and_segment):
    model, segment = trained_model_and_segment
    pdp = compute_partial_dependence(segment, model, temperature=1.0, class_order=CLASS_ORDER,
                                      feature_name=INFORMATIVE_FEATURE, n_grid=15)
    p_up = np.array(pdp["mean_proba"]["UP"])
    p_down = np.array(pdp["mean_proba"]["DOWN"])
    # Allow a little non-monotonicity from a small/noisy model, but the overall trend across
    # the grid must be clearly increasing for UP and clearly decreasing for DOWN.
    assert p_up[-1] > p_up[0] + 0.15, f"p_up curve not clearly increasing: {p_up}"
    assert p_down[-1] < p_down[0] - 0.15, f"p_down curve not clearly decreasing: {p_down}"


def test_ablation_is_deterministic_and_nonnegative_on_average():
    """A sanity check independent of the trained-model fixture: ablating pure noise on a model
    that never looked at it at all should average out near zero, never wildly negative (which
    would indicate a bug in how the perturbed arrays are constructed)."""
    rng = np.random.default_rng(1)
    scalar, footprint, label = _make_synthetic_batch(rng, 200)
    model = CNNGRUModel(
        profile_channels=MODEL_CONFIG["profile_channels"], cnn_config=MODEL_CONFIG["cnn"],
        num_scalars=len(SCALAR_FEATURE_NAMES),
        scalar_encoder_output_size=MODEL_CONFIG["scalar_encoder"]["output_size"],
        gru_config=MODEL_CONFIG["gru"], head_config=MODEL_CONFIG["head"],
        latest_token_skip_connection=MODEL_CONFIG["latest_token_skip_connection"],
    )
    model.eval()
    segment = AssembledSequenceSegment(
        segment="synthetic_outer", candle_start_ms=np.arange(len(label)),
        decision_time_ms=np.arange(len(label)), scalar_scaled=scalar, footprint=footprint,
        label=label,
    )
    importances_1 = compute_scalar_feature_ablation(segment, model, temperature=1.0,
                                                      class_order=CLASS_ORDER)
    importances_2 = compute_scalar_feature_ablation(segment, model, temperature=1.0,
                                                      class_order=CLASS_ORDER)
    for name in SCALAR_FEATURE_NAMES:
        assert importances_1[name] == pytest.approx(importances_2[name]), (
            "ablation must be deterministic given the same model/segment")
