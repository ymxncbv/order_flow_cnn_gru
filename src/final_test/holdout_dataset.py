"""Milestone 8's HOLDOUT dataset assembly - the ONLY function anywhere in this codebase that
filters `segment == SEGMENT_HOLDOUT`.

src.models.dataset's assemble_single_candle_dataset/assemble_sequence_dataset are structurally
incapable of returning HOLDOUT rows (FR-E) - there is no parameter that can make them do so, and
that guarantee is exactly why this function lives in a SEPARATE module rather than being added
as an option there: mixing it in would make that module's "structurally unreachable" claim false
for anyone reading it in isolation. This module is the deliberate, narrow, single exception, and
it is only ever imported by src.final_test.final_test_runner (never by any other job type or API
endpoint) - the authorization boundary is architectural, not a runtime flag.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.paths import DATASETS_ROOT, FEATURES_ROOT
from src.features.scalars import SCALAR_FEATURE_NAMES
from src.final_test.final_fold import FINAL_FOLD_DEFINITION_FILENAME
from src.labels.purged_folds import SEGMENT_HOLDOUT
from src.models.dataset import (
    AssembledSequenceSegment,
    IncompatibleAssemblyError,
    grid_index_for,
    load_and_validate_fold_feature_artifacts,
)


def assemble_holdout_sequence_dataset(
    symbol: str,
    final_fold_artifact_id: str,
    feature_artifact_id: str,
    class_order: list[str],
    sequence_length: int,
    *,
    reject_sequences_with_invalid_candles: bool = True,
    datasets_root: Path = DATASETS_ROOT,
    features_root: Path = FEATURES_ROOT,
) -> AssembledSequenceSegment:
    """Mirrors src.models.dataset.assemble_sequence_dataset's per-segment body exactly, but for
    SEGMENT_HOLDOUT alone against a Milestone 8 final-fold artifact."""
    if sequence_length < 1:
        raise ValueError(f"sequence_length must be >= 1, got {sequence_length}")

    loaded = load_and_validate_fold_feature_artifacts(
        symbol, final_fold_artifact_id, feature_artifact_id, datasets_root, features_root,
        fold_definition_filename=FINAL_FOLD_DEFINITION_FILENAME,
    )
    sample_index = loaded.sample_index
    segment_col = sample_index.column("segment").to_numpy(zero_copy_only=False)
    sample_valid_col = sample_index.column("sample_valid").to_numpy(zero_copy_only=False)
    run_length_col = sample_index.column("valid_run_length").to_numpy(zero_copy_only=False)
    decision_start_col = sample_index.column("decision_candle_start_ms").to_numpy(zero_copy_only=False)
    decision_time_col = sample_index.column("decision_time_ms").to_numpy(zero_copy_only=False)
    label_col = sample_index.column("label").to_numpy(zero_copy_only=False)
    entry_price_col = sample_index.column("entry_reference_price").to_numpy(zero_copy_only=False)
    entry_time_col = sample_index.column("entry_reference_time_ms").to_numpy(zero_copy_only=False)
    upper_price_col = sample_index.column("upper_price").to_numpy(zero_copy_only=False)
    lower_price_col = sample_index.column("lower_price").to_numpy(zero_copy_only=False)
    mfe_col = sample_index.column("max_favorable_excursion_bps").to_numpy(zero_copy_only=False)
    mae_col = sample_index.column("max_adverse_excursion_bps").to_numpy(zero_copy_only=False)
    ret_tb_col = sample_index.column("return_at_time_barrier_bps").to_numpy(zero_copy_only=False)
    label_end_col = sample_index.column("label_end_time_ms").to_numpy(zero_copy_only=False)

    num_scalars = len(SCALAR_FEATURE_NAMES)
    footprint_shape = tuple(loaded.footprints.shape[1:])

    seg = SEGMENT_HOLDOUT
    mask = sample_valid_col & (segment_col == seg) & (run_length_col >= sequence_length)
    starts = decision_start_col[mask]
    n = len(starts)
    if n == 0:
        return AssembledSequenceSegment(
            segment=seg, candle_start_ms=starts, decision_time_ms=decision_time_col[mask],
            scalar_scaled=np.zeros((0, sequence_length, num_scalars), dtype=np.float32),
            footprint=np.zeros((0, sequence_length, *footprint_shape), dtype=np.float32),
            label=label_col[mask],
            entry_reference_price=entry_price_col[mask], entry_reference_time_ms=entry_time_col[mask],
            upper_price=upper_price_col[mask], lower_price=lower_price_col[mask],
            max_favorable_excursion_bps=mfe_col[mask], max_adverse_excursion_bps=mae_col[mask],
            return_at_time_barrier_bps=ret_tb_col[mask], label_end_time_ms=label_end_col[mask],
        )

    end_idx = grid_index_for(starts, loaded, seg)
    window_idx = end_idx[:, None] + np.arange(-(sequence_length - 1), 1)[None, :]
    if window_idx.min() < 0:
        raise IncompatibleAssemblyError(
            f"{seg}: a sequence window reaches before the feature artifact's grid start - "
            "valid_run_length should have prevented this (fold/feature artifact mismatch?)"
        )

    if not np.all(loaded.feature_is_valid[end_idx]) or not np.all(loaded.feature_warmup[end_idx]):
        raise IncompatibleAssemblyError(
            f"{seg}: sample_valid=True in the final-fold artifact but the feature artifact "
            "marks the decision candle as invalid or warm-up-incomplete"
        )
    if reject_sequences_with_invalid_candles and not np.all(loaded.feature_is_valid[window_idx]):
        raise IncompatibleAssemblyError(
            f"{seg}: a sequence window contains a feature-artifact-invalid candle despite "
            "valid_run_length >= T - fold/feature artifacts disagree on candle validity"
        )

    scalar_scaled = loaded.scalar_scaled_cols[window_idx].astype(np.float32)
    footprint = loaded.footprints[window_idx].astype(np.float32)
    if not (np.all(np.isfinite(scalar_scaled)) and np.all(np.isfinite(footprint))):
        raise IncompatibleAssemblyError(
            f"{seg}: non-finite values in scalar_scaled or footprint for a sample_valid "
            "sequence - refusing to hand non-finite inputs to any model"
        )

    return AssembledSequenceSegment(
        segment=seg,
        candle_start_ms=starts,
        decision_time_ms=decision_time_col[mask],
        scalar_scaled=scalar_scaled,
        footprint=footprint,
        label=label_col[mask],
        entry_reference_price=entry_price_col[mask], entry_reference_time_ms=entry_time_col[mask],
        upper_price=upper_price_col[mask], lower_price=lower_price_col[mask],
        max_favorable_excursion_bps=mfe_col[mask], max_adverse_excursion_bps=mae_col[mask],
        return_at_time_barrier_bps=ret_tb_col[mask], label_end_time_ms=label_end_col[mask],
    )
