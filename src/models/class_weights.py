"""Class weights (systemplan.txt 20.4), computed from the training (fit) fold only.

for class c:
    frequency_c   = class_count_c / total_training_samples
    raw_weight_c  = 1 / sqrt(frequency_c)
    weight_c      = raw_weight_c / mean(raw_weights)
    weight_c      = min(weight_c, 3.0)          # cap
    (renormalize after capping)

"Use these weights in cross-entropy only if class imbalance is materially affecting
minority-class learning. Always report an unweighted-loss experiment as an ablation." -
src.models.cnn_gru_trainer always trains both a weighted and an unweighted variant; this
module only computes the weight vector itself.
"""
from __future__ import annotations

import numpy as np

MAX_WEIGHT = 3.0


def compute_class_weights(y_fit: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y_fit.astype(np.int64), minlength=n_classes).astype(np.float64)
    if counts.sum() == 0:
        raise ValueError("cannot compute class weights from an empty training set")
    if (counts == 0).any():
        raise ValueError(
            f"class(es) {[i for i, c in enumerate(counts) if c == 0]} have zero training "
            "samples - 1/sqrt(frequency) is undefined for an absent class"
        )
    frequency = counts / counts.sum()
    raw_weight = 1.0 / np.sqrt(frequency)
    weight = raw_weight / raw_weight.mean()
    weight = np.minimum(weight, MAX_WEIGHT)
    # Renormalize after capping so the mean weight is 1.0 again (keeps the effective loss
    # scale comparable to the unweighted ablation run).
    weight = weight / weight.mean()
    return weight
