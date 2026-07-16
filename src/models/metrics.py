"""Classification metrics (systemplan.txt 27.1).

Shared by BaselineTrainer (Milestone 5) and CNNGRUTrainer (Milestone 6) - one implementation,
so every model in the "Experiments" comparison table is scored identically.

Do not rely primarily on raw accuracy (27.1's explicit instruction): callers should lead with
balanced_accuracy / macro_f1 / multiclass_log_loss when comparing models, not "accuracy".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


@dataclass
class ClassificationMetrics:
    n: int
    multiclass_log_loss: float
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    per_class_precision: dict[str, float]
    per_class_recall: dict[str, float]
    per_class_f1: dict[str, float]
    confusion_matrix: list[list[int]]
    per_class_roc_auc_ovr: dict[str, float]
    macro_roc_auc_ovr: float
    brier_score: float
    expected_calibration_error: float
    class_support: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "multiclass_log_loss": self.multiclass_log_loss,
            "accuracy": self.accuracy,
            "balanced_accuracy": self.balanced_accuracy,
            "macro_f1": self.macro_f1,
            "per_class_precision": self.per_class_precision,
            "per_class_recall": self.per_class_recall,
            "per_class_f1": self.per_class_f1,
            "confusion_matrix": self.confusion_matrix,
            "per_class_roc_auc_ovr": self.per_class_roc_auc_ovr,
            "macro_roc_auc_ovr": self.macro_roc_auc_ovr,
            "brier_score": self.brier_score,
            "expected_calibration_error": self.expected_calibration_error,
            "class_support": self.class_support,
        }


def _expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, n_bins: int) -> float:
    """Standard top-label ECE: bin by the model's own max-class confidence, weight each bin's
    |accuracy - mean confidence| by its population fraction."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(confidence)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi) if lo > 0 else (confidence >= lo) & (confidence <= hi)
        if not in_bin.any():
            continue
        bin_acc = float(correct[in_bin].mean())
        bin_conf = float(confidence[in_bin].mean())
        ece += (in_bin.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


_METRIC_DIRECTION = {
    "accuracy": "higher",
    "balanced_accuracy": "higher",
    "macro_f1": "higher",
    "macro_roc_auc_ovr": "higher",
    "multiclass_log_loss": "lower",
    "brier_score": "lower",
    "expected_calibration_error": "lower",
}


def aggregate_metrics_across_seeds(metric_dicts: list[dict]) -> dict:
    """systemplan.txt 20.5: report median/best/worst/std across at least 5 random seeds -
    never only the best seed. Each headline metric is aggregated independently, accounting
    for whether higher or lower is better for that particular metric."""
    out: dict = {}
    for name, direction in _METRIC_DIRECTION.items():
        values = np.array([m[name] for m in metric_dicts if np.isfinite(m.get(name, float("nan")))])
        if len(values) == 0:
            continue
        out[name] = {
            "median": float(np.median(values)),
            "best": float(values.max() if direction == "higher" else values.min()),
            "worst": float(values.min() if direction == "higher" else values.max()),
            "std": float(values.std()),
            "n_seeds": int(len(values)),
        }
    return out


def compute_classification_metrics(
    y_true: np.ndarray, y_proba: np.ndarray, class_order: list[str], *, n_calibration_bins: int = 15,
) -> ClassificationMetrics:
    """y_true: [n] int labels in [0, len(class_order)). y_proba: [n, len(class_order)],
    rows summing to 1. Every metric here is computed on whatever slice is passed in - callers
    are responsible for only ever passing outer-evaluation data for reported comparisons
    (FR-D): this module has no concept of segments and enforces nothing about leakage."""
    n_classes = len(class_order)
    labels = list(range(n_classes))
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = np.argmax(y_proba, axis=1)

    logloss = float(log_loss(y_true, y_proba, labels=labels))
    accuracy = float(np.mean(y_pred == y_true))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1_score = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class_auc: dict[str, float] = {}
    for k, name in enumerate(class_order):
        y_binary = (y_true == k).astype(int)
        if y_binary.sum() == 0 or y_binary.sum() == len(y_binary):
            per_class_auc[name] = float("nan")  # undefined: class absent or the whole slice
            continue
        per_class_auc[name] = float(roc_auc_score(y_binary, y_proba[:, k]))
    finite_aucs = [v for v in per_class_auc.values() if np.isfinite(v)]
    macro_auc = float(np.mean(finite_aucs)) if finite_aucs else float("nan")

    # Multiclass Brier score (Murphy's sum-of-squares form): mean over samples of
    # sum_k (p_k - one_hot_k)^2 - NOT divided by n_classes, matching the common convention.
    one_hot = np.eye(n_classes)[y_true]
    brier = float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1)))

    confidence = y_proba[np.arange(len(y_true)), y_pred]
    correct = (y_pred == y_true).astype(float)
    ece = _expected_calibration_error(confidence, correct, n_calibration_bins)

    return ClassificationMetrics(
        n=len(y_true),
        multiclass_log_loss=logloss,
        accuracy=accuracy,
        balanced_accuracy=balanced_acc,
        macro_f1=macro_f1_score,
        per_class_precision={name: float(precision[k]) for k, name in enumerate(class_order)},
        per_class_recall={name: float(recall[k]) for k, name in enumerate(class_order)},
        per_class_f1={name: float(f1[k]) for k, name in enumerate(class_order)},
        confusion_matrix=cm.tolist(),
        per_class_roc_auc_ovr=per_class_auc,
        macro_roc_auc_ovr=macro_auc,
        brier_score=brier,
        expected_calibration_error=ece,
        class_support={name: int(support[k]) for k, name in enumerate(class_order)},
    )
