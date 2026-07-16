"""ProbabilityCalibrator (systemplan.txt component 15; section 21).

Neural-network softmax probabilities may be overconfident. Fits a scalar temperature T > 0
via:
    calibrated_probabilities = softmax(logits / T)
by minimizing log loss on inner_calibration predictions ONLY (systemplan calls this
"validation predictions" - in this project's terminology that is the fold's
inner_calibration segment, per FR-D; never the fit segment, never outer_evaluation, never
HOLDOUT). One calibration object (one temperature) per trained model instance (i.e. per
seed's model on a given fold) - src.models.cnn_gru_trainer fits and stores one per seed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss

MIN_TEMPERATURE = 1e-3
MAX_TEMPERATURE = 100.0


class TemperatureFitError(RuntimeError):
    """scipy's bounded optimizer did not converge, or returned a non-finite temperature -
    never silently hand back a broken calibration object."""


@dataclass(frozen=True)
class TemperatureCalibration:
    temperature: float


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(inner_logits: np.ndarray, inner_labels: np.ndarray, n_classes: int
                     ) -> TemperatureCalibration:
    """Fits T by minimizing log loss on the given (inner_calibration-only) logits/labels.
    Callers must never pass fit-segment, outer-evaluation, or holdout logits here - this
    function has no way to check that itself, so it is the caller's responsibility (mirrors
    metrics.compute_classification_metrics, which is equally segment-agnostic by design)."""
    labels = list(range(n_classes))

    def objective(log_t: float) -> float:
        t = np.exp(log_t)  # optimize in log-space so T stays positive without a hard bound
        proba = _softmax(inner_logits / t)
        return log_loss(inner_labels, proba, labels=labels)

    result = minimize_scalar(objective, bounds=(np.log(MIN_TEMPERATURE), np.log(MAX_TEMPERATURE)),
                              method="bounded")
    if not result.success:
        raise TemperatureFitError(
            f"temperature optimization did not converge: {getattr(result, 'message', result)}"
        )
    temperature = float(np.exp(result.x))
    if not np.isfinite(temperature) or temperature <= 0:
        raise TemperatureFitError(
            f"temperature optimization returned a non-finite or non-positive value: {temperature}"
        )
    return TemperatureCalibration(temperature=temperature)


def apply_temperature(logits: np.ndarray, calibration: TemperatureCalibration) -> np.ndarray:
    return _softmax(logits / calibration.temperature)
