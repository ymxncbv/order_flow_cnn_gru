"""Shared loading/scoring helpers for the project's model-interpretability tooling (a
project-requested addition, not part of systemplan.txt itself - examining what an
already-trained CNN-GRU checkpoint has actually learned, after Milestone 6's staged training).

Both techniques in this package (ablation.py, partial_dependence.py) run against a fold's
OUTER-EVALUATION segment only - reusing the exact same assemble_sequence_dataset(...).
segments[SEGMENT_OUTER] every other outer-evaluation consumer in this project already uses, so
the holdout-blindness guarantee (FR-E) is inherited for free, not re-implemented. The frozen
temperature from the checkpoint's own training report is used verbatim - never refit here,
matching every other place in this project that touches a trained model's calibration.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.paths import DATASETS_ROOT, FEATURES_ROOT, REPORTS_ROOT
from src.labels.purged_folds import SEGMENT_OUTER
from src.models.calibration import TemperatureCalibration, apply_temperature
from src.models.dataset import AssembledSequenceSegment, assemble_sequence_dataset
from src.models.inference import LoadedCheckpoint, load_cnn_gru_checkpoint
from src.models.metrics import compute_classification_metrics
from src.models.training_loop import predict_logits, select_device


def load_outer_segment_and_checkpoint(
    symbol: str, fold_artifact_id: str, feature_artifact_id: str, cnn_gru_artifact_id: str,
    variant: str, seed: int, sequence_length: int, class_order: list[str], *,
    reject_sequences_with_invalid_candles: bool = True,
    datasets_root: Path = DATASETS_ROOT, features_root: Path = FEATURES_ROOT,
    reports_root: Path = REPORTS_ROOT,
) -> tuple[AssembledSequenceSegment, LoadedCheckpoint]:
    """Loads exactly what every interpretability technique in this package needs: the fold's
    real outer-evaluation samples (never holdout - assemble_sequence_dataset structurally
    cannot return it) and the already-trained checkpoint being examined."""
    assembled = assemble_sequence_dataset(
        symbol, fold_artifact_id, feature_artifact_id, class_order, sequence_length,
        reject_sequences_with_invalid_candles=reject_sequences_with_invalid_candles,
        datasets_root=datasets_root, features_root=features_root,
    )
    segment = assembled.segments[SEGMENT_OUTER]
    checkpoint = load_cnn_gru_checkpoint(symbol, cnn_gru_artifact_id, variant, seed,
                                          reports_root=reports_root)
    return segment, checkpoint


def score_log_loss(
    model, temperature: float, scalar_scaled: np.ndarray, footprint: np.ndarray,
    label: np.ndarray, class_order: list[str],
) -> float:
    """The one scoring primitive both ablation checks need: predict -> apply the checkpoint's
    OWN frozen temperature (never refit) -> multiclass log-loss against real labels."""
    device = select_device()
    logits = predict_logits(model, scalar_scaled, footprint, device=device)
    proba = apply_temperature(logits, TemperatureCalibration(temperature=temperature))
    return compute_classification_metrics(label, proba, class_order).multiclass_log_loss


def predict_proba(
    model, temperature: float, scalar_scaled: np.ndarray, footprint: np.ndarray,
) -> np.ndarray:
    """Same predict -> frozen-temperature pipeline as score_log_loss, but returns the raw
    per-class probabilities (used by partial_dependence.py, which has no ground truth to score
    against - only the resulting probability curve matters there)."""
    device = select_device()
    logits = predict_logits(model, scalar_scaled, footprint, device=device)
    return apply_temperature(logits, TemperatureCalibration(temperature=temperature))
