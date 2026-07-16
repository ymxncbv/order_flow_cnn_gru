"""Partial dependence plots for an already-trained CNN-GRU checkpoint.

For one scalar feature, sweeps its value (at the decision candle only - the last sequence
position) across its real observed range, holding every other value for every sample -
including every other timestep of that same feature - at its real, per-sample value. This is a
genuine per-sample partial-dependence intervention ("if this candle's own reading of this
feature had been v, what would the model have predicted"), not a synthetic fixed input, and the
resulting curve is the average predicted probability across all real samples at each grid
value.
"""
from __future__ import annotations

import numpy as np

from src.features.scalars import SCALAR_FEATURE_NAMES
from src.interpretability.common import predict_proba
from src.models.dataset import AssembledSequenceSegment


def compute_partial_dependence(
    segment: AssembledSequenceSegment, model, temperature: float, class_order: list[str],
    feature_name: str, n_grid: int = 21,
) -> dict:
    if feature_name not in SCALAR_FEATURE_NAMES:
        raise ValueError(f"unknown scalar feature {feature_name!r}")
    j = SCALAR_FEATURE_NAMES.index(feature_name)
    last_t = segment.scalar_scaled.shape[1] - 1

    observed = segment.scalar_scaled[:, last_t, j]
    low, high = np.percentile(observed, [1, 99])
    grid_values = np.linspace(low, high, n_grid)

    mean_proba_by_class: dict[str, list[float]] = {name: [] for name in class_order}
    for v in grid_values:
        perturbed = segment.scalar_scaled.copy()
        perturbed[:, last_t, j] = v
        proba = predict_proba(model, temperature, perturbed, segment.footprint)
        mean_proba = proba.mean(axis=0)
        for k, name in enumerate(class_order):
            mean_proba_by_class[name].append(float(mean_proba[k]))

    return {
        "feature_name": feature_name,
        "grid_values": [float(v) for v in grid_values],
        "mean_proba": mean_proba_by_class,
    }
