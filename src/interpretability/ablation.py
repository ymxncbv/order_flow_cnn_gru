"""Ablation/permutation importance for an already-trained CNN-GRU checkpoint.

Answers two questions by replacing one piece of the real input with a "neutral" constant and
measuring how much worse (or not) the model's real log-loss gets on the fold's real
outer-evaluation segment:
  - compute_scalar_feature_ablation: which of the 16 scalar features actually mattered?
  - compute_timestep_ablation: how far back into the sequence does the lookback window
    actually matter?

A positive delta (ablated_log_loss - baseline_log_loss > 0) means removing that piece of
information made predictions worse - i.e. the model was relying on it. Near-zero or negative
means it wasn't.
"""
from __future__ import annotations

import numpy as np

from src.features.scalars import SCALAR_FEATURE_NAMES
from src.interpretability.common import score_log_loss
from src.models.dataset import AssembledSequenceSegment


def compute_scalar_feature_ablation(
    segment: AssembledSequenceSegment, model, temperature: float, class_order: list[str],
) -> dict[str, float]:
    """For each of the 16 scalar features, replace its value (at every timestep, every sample)
    with its own median observed in this segment, and record how much worse the real log-loss
    gets. Footprint is left untouched."""
    baseline = score_log_loss(model, temperature, segment.scalar_scaled, segment.footprint,
                               segment.label, class_order)
    importances: dict[str, float] = {}
    for j, name in enumerate(SCALAR_FEATURE_NAMES):
        median_value = float(np.median(segment.scalar_scaled[:, :, j]))
        perturbed = segment.scalar_scaled.copy()
        perturbed[:, :, j] = median_value
        ablated = score_log_loss(model, temperature, perturbed, segment.footprint,
                                  segment.label, class_order)
        importances[name] = ablated - baseline
    return importances


def compute_timestep_ablation(
    segment: AssembledSequenceSegment, model, temperature: float, class_order: list[str],
) -> list[float]:
    """For each of the T sequence positions (0 = furthest back, T-1 = the decision candle
    itself), replace that position's scalar block with the per-feature medians (the same ones
    compute_scalar_feature_ablation uses) AND its footprint block with the segment's mean
    footprint shape - a "featureless" candle at that position, all other positions left at
    their real values - and record the log-loss increase. Answers "how far back does the
    lookback window actually matter."""
    baseline = score_log_loss(model, temperature, segment.scalar_scaled, segment.footprint,
                               segment.label, class_order)
    per_feature_median = np.median(segment.scalar_scaled, axis=(0, 1))  # [16]
    mean_footprint = segment.footprint.mean(axis=(0, 1))  # [2, 65]

    sequence_length = segment.scalar_scaled.shape[1]
    deltas: list[float] = []
    for t in range(sequence_length):
        perturbed_scalar = segment.scalar_scaled.copy()
        perturbed_scalar[:, t, :] = per_feature_median
        perturbed_footprint = segment.footprint.copy()
        perturbed_footprint[:, t, :, :] = mean_footprint
        ablated = score_log_loss(model, temperature, perturbed_scalar, perturbed_footprint,
                                  segment.label, class_order)
        deltas.append(ablated - baseline)
    return deltas
