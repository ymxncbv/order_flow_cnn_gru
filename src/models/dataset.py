"""DatasetAssembler (systemplan.txt component 12; Milestones 5 and 6).

Joins one fold's sample index (Milestone 4: fit / inner_calibration / outer_evaluation /
HOLDOUT segments with purge + warm-up + label columns) against that fold's feature artifact
(Milestone 3: per-candle footprints + scalar features) to produce ready-to-train arrays.

Scope, by design:
  - Only fit / inner_calibration / outer_evaluation are ever assembled. HOLDOUT is never read
    here, regardless of what a caller might ask for (FR-E): the fold artifact's
    sample_index.parquet does carry HOLDOUT rows for the sealed Milestone 8 workflow, but this
    module's segment loop simply never visits that segment - there is no parameter that can
    make it do so.
  - assemble_single_candle_dataset (Milestone 5) is a ONE-CANDLE (T=1) join, matching
    systemplan.txt 22.1-22.5 (all explicitly single-candle / "No GRU").
  - assemble_sequence_dataset (Milestone 6) windows T consecutive candles ending at each
    decision candle, using valid_run_length (persisted by PurgedFoldBuilder specifically for
    this) to guarantee T consecutive valid candles exist causally before/at the decision
    point - no sample is included unless its full lookback window is available.
  - Not persisted as a disk artifact: the join is cheap and fully reconstructible from the
    fold + feature artifacts already on disk, so storing a third redundant copy would violate
    the same FR-B principle that keeps Silver ephemeral.
  - load_and_validate_fold_feature_artifacts/grid_index_for are public (not underscore-private)
    because Milestone 8's src.final_test.holdout_dataset reuses them - they are pure artifact-
    loading/grid-alignment utilities with no segment-filtering logic at all, so sharing them
    does not weaken the HOLDOUT guarantee above: which segments get visited is decided entirely
    by each assemble_* function's own segment loop, never by these helpers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.candles.candle_builder import DEFAULT_INTERVAL_MS
from src.common.artifacts import verify_bundle
from src.common.paths import DATASETS_ROOT, FEATURES_ROOT
from src.features.build import FEATURE_TRANSFORM_FILENAME, FOOTPRINTS_FILENAME, SCALARS_FILENAME
from src.features.build import artifact_dir as feature_artifact_dir
from src.features.scalars import SCALAR_FEATURE_NAMES
from src.labels.purged_folds import (
    FOLD_DEFINITION_FILENAME,
    SAMPLE_INDEX_FILENAME,
    SEGMENT_FIT,
    SEGMENT_INNER,
    SEGMENT_OUTER,
)
from src.labels.purged_folds import fold_artifact_dir as _fold_artifact_dir

ASSEMBLED_SEGMENTS = (SEGMENT_FIT, SEGMENT_INNER, SEGMENT_OUTER)


class IncompatibleAssemblyError(RuntimeError):
    """The fold artifact and feature artifact do not describe the same fold, or the feature
    artifact's candle grid does not cover a sample the fold artifact claims is valid."""


@dataclass
class AssembledSegment:
    segment: str
    candle_start_ms: np.ndarray      # [n] int64
    decision_time_ms: np.ndarray     # [n] int64
    scalar_raw: np.ndarray           # [n, 16] float64, unscaled feature values (diagnostics)
    scalar_scaled: np.ndarray        # [n, 16] float64, what models actually consume
    footprint: np.ndarray            # [n, 2, 65] float64 (volume, delta channels)
    label: np.ndarray                # [n] int8, values in {0,1,2} matching class_order

    @property
    def n(self) -> int:
        return len(self.label)


@dataclass
class AssembledSequenceSegment:
    segment: str
    candle_start_ms: np.ndarray      # [n] int64, the DECISION (last) candle of each sequence
    decision_time_ms: np.ndarray     # [n] int64
    scalar_scaled: np.ndarray        # [n, T, 16] float32
    footprint: np.ndarray            # [n, T, 2, 65] float32
    label: np.ndarray                # [n] int8, label of the decision (last) candle
    # Milestone 7: the label artifact's own barrier/excursion fields for the decision candle,
    # carried through in perfect alignment with the arrays above (same mask, same order) so
    # the backtester never needs a second independent join back to sample_index.parquet.
    entry_reference_price: np.ndarray = None       # [n] float64
    entry_reference_time_ms: np.ndarray = None     # [n] int64
    upper_price: np.ndarray = None                 # [n] float64
    lower_price: np.ndarray = None                 # [n] float64
    max_favorable_excursion_bps: np.ndarray = None  # [n] float64
    max_adverse_excursion_bps: np.ndarray = None    # [n] float64
    return_at_time_barrier_bps: np.ndarray = None   # [n] float64
    label_end_time_ms: np.ndarray = None            # [n] int64

    @property
    def n(self) -> int:
        return len(self.label)


@dataclass
class AssembledDataset:
    symbol: str
    fold_id: int
    fold_artifact_id: str
    feature_artifact_id: str
    class_order: list[str]
    scalar_feature_names: list[str]
    footprint_shape: tuple[int, int]
    segments: dict[str, AssembledSegment]


@dataclass
class AssembledSequenceDataset:
    symbol: str
    fold_id: int
    fold_artifact_id: str
    feature_artifact_id: str
    class_order: list[str]
    scalar_feature_names: list[str]
    footprint_shape: tuple[int, int]
    sequence_length: int
    segments: dict[str, AssembledSequenceSegment]


@dataclass
class _LoadedArtifacts:
    fold_definition: dict
    sample_index: object  # pa.Table
    grid_start: int
    grid_len: int
    feature_candle_start: np.ndarray
    feature_is_valid: np.ndarray
    feature_warmup: np.ndarray
    scalar_raw_cols: np.ndarray
    scalar_scaled_cols: np.ndarray
    footprints: np.ndarray


def load_and_validate_fold_feature_artifacts(
    symbol: str, fold_artifact_id: str, feature_artifact_id: str,
    datasets_root: Path, features_root: Path, *,
    fold_definition_filename: str = FOLD_DEFINITION_FILENAME,
) -> _LoadedArtifacts:
    """Pure grid-alignment/loading utility with no segment-filtering logic of its own - shared
    by this module's own (holdout-blind, per the module docstring) assemble_* functions AND by
    src.final_test.holdout_dataset's isolated holdout assembly, via the same fold-artifact
    directory shape but a different definition filename (Milestone 8's final-fold artifacts
    publish `final_fold_definition.json`, never `fold_definition.json` - see
    src.final_test.final_fold)."""
    fold_dir = _fold_artifact_dir(datasets_root, symbol, fold_artifact_id)
    if not verify_bundle(fold_dir, fold_artifact_id):
        raise IncompatibleAssemblyError(
            f"fold artifact {fold_artifact_id} at {fold_dir} is missing or fails hash "
            "verification - rebuild it before assembling a dataset from it"
        )
    feature_dir = feature_artifact_dir(features_root, symbol, feature_artifact_id)
    if not verify_bundle(feature_dir, feature_artifact_id):
        raise IncompatibleAssemblyError(
            f"feature artifact {feature_artifact_id} at {feature_dir} is missing or fails "
            "hash verification - rebuild it before assembling a dataset from it"
        )

    fold_definition = json.loads((fold_dir / fold_definition_filename).read_text())
    transform = json.loads((feature_dir / FEATURE_TRANSFORM_FILENAME).read_text())

    # Cross-artifact compatibility (same category of check as the Milestone 4 review's
    # label/fold compatibility gate, blocking fix 5): a feature artifact built for a
    # different fold window could otherwise silently misalign with this fold's samples.
    if fold_definition["symbol"] != symbol or transform["symbol"] != symbol:
        raise IncompatibleAssemblyError(
            f"symbol mismatch: fold={fold_definition['symbol']!r} "
            f"feature={transform['symbol']!r} requested={symbol!r}"
        )
    if fold_definition["fold_window"] != transform["fold_window"]:
        raise IncompatibleAssemblyError(
            "fold artifact and feature artifact were built from different fold windows: "
            f"fold={fold_definition['fold_window']} feature={transform['fold_window']}"
        )

    sample_index = pq.read_table(str(fold_dir / SAMPLE_INDEX_FILENAME))
    scalars = pq.read_table(str(feature_dir / SCALARS_FILENAME))
    footprints = np.load(feature_dir / FOOTPRINTS_FILENAME)
    if footprints.shape[0] != scalars.num_rows:
        raise IncompatibleAssemblyError(
            f"feature artifact is internally inconsistent: footprints rows "
            f"({footprints.shape[0]}) != scalars rows ({scalars.num_rows})"
        )

    feature_candle_start = scalars.column("candle_start_ms").to_numpy(zero_copy_only=False)
    if len(feature_candle_start) >= 2:
        observed_interval = int(feature_candle_start[1] - feature_candle_start[0])
        if observed_interval != DEFAULT_INTERVAL_MS:
            raise IncompatibleAssemblyError(
                f"feature artifact candle grid interval ({observed_interval}ms) != the "
                f"system's fixed candle interval ({DEFAULT_INTERVAL_MS}ms)"
            )
    grid_start = int(feature_candle_start[0])
    grid_len = len(feature_candle_start)
    feature_is_valid = scalars.column("is_valid").to_numpy(zero_copy_only=False)
    feature_warmup = scalars.column("warmup_complete").to_numpy(zero_copy_only=False)
    scalar_raw_cols = np.stack(
        [scalars.column(name).to_numpy(zero_copy_only=False) for name in SCALAR_FEATURE_NAMES],
        axis=1,
    )
    scalar_scaled_cols = np.stack(
        [scalars.column(f"{name}_scaled").to_numpy(zero_copy_only=False)
         for name in SCALAR_FEATURE_NAMES],
        axis=1,
    )

    return _LoadedArtifacts(
        fold_definition=fold_definition, sample_index=sample_index,
        grid_start=grid_start, grid_len=grid_len, feature_candle_start=feature_candle_start,
        feature_is_valid=feature_is_valid, feature_warmup=feature_warmup,
        scalar_raw_cols=scalar_raw_cols, scalar_scaled_cols=scalar_scaled_cols,
        footprints=footprints,
    )


def grid_index_for(starts: np.ndarray, loaded: _LoadedArtifacts, seg: str) -> np.ndarray:
    idx = (starts - loaded.grid_start) // DEFAULT_INTERVAL_MS
    out_of_range = (idx < 0) | (idx >= loaded.grid_len)
    if out_of_range.any():
        raise IncompatibleAssemblyError(
            f"{int(out_of_range.sum())} '{seg}' sample(s) fall outside the feature "
            f"artifact's candle grid [{loaded.grid_start}, "
            f"{loaded.grid_start + loaded.grid_len * DEFAULT_INTERVAL_MS})"
        )
    idx = idx.astype(np.int64)
    mismatched = loaded.feature_candle_start[idx] != starts
    if mismatched.any():
        raise IncompatibleAssemblyError(
            f"{int(mismatched.sum())} '{seg}' sample(s) map to a feature-grid row with a "
            "different candle_start_ms - grid is not contiguous as assumed"
        )
    return idx


def assemble_single_candle_dataset(
    symbol: str,
    fold_artifact_id: str,
    feature_artifact_id: str,
    class_order: list[str],
    *,
    datasets_root: Path = DATASETS_ROOT,
    features_root: Path = FEATURES_ROOT,
    fold_definition_filename: str = FOLD_DEFINITION_FILENAME,
) -> AssembledDataset:
    loaded = load_and_validate_fold_feature_artifacts(
        symbol, fold_artifact_id, feature_artifact_id, datasets_root, features_root,
        fold_definition_filename=fold_definition_filename)
    sample_index = loaded.sample_index
    segment_col = sample_index.column("segment").to_numpy(zero_copy_only=False)
    sample_valid_col = sample_index.column("sample_valid").to_numpy(zero_copy_only=False)
    decision_start_col = sample_index.column("decision_candle_start_ms").to_numpy(zero_copy_only=False)
    decision_time_col = sample_index.column("decision_time_ms").to_numpy(zero_copy_only=False)
    label_col = sample_index.column("label").to_numpy(zero_copy_only=False)

    segments: dict[str, AssembledSegment] = {}
    for seg in ASSEMBLED_SEGMENTS:  # HOLDOUT is never in this tuple - see module docstring
        mask = sample_valid_col & (segment_col == seg)
        starts = decision_start_col[mask]
        n = len(starts)
        if n == 0:
            segments[seg] = AssembledSegment(
                segment=seg, candle_start_ms=starts, decision_time_ms=decision_time_col[mask],
                scalar_raw=np.zeros((0, len(SCALAR_FEATURE_NAMES))),
                scalar_scaled=np.zeros((0, len(SCALAR_FEATURE_NAMES))),
                footprint=np.zeros((0, *loaded.footprints.shape[1:])),
                label=label_col[mask],
            )
            continue

        idx = grid_index_for(starts, loaded, seg)
        # Cross-check against the fold's own warm-up/validity flags (Milestone 4 review,
        # blocking fix 2's shared warm-up helper should make these agree exactly; a mismatch
        # here means the two artifacts were built against incompatible candle histories).
        if not np.all(loaded.feature_is_valid[idx]) or not np.all(loaded.feature_warmup[idx]):
            raise IncompatibleAssemblyError(
                f"{seg}: sample_valid=True in the fold artifact but the feature artifact "
                "marks the same candle as invalid or warm-up-incomplete"
            )

        scalar_raw = loaded.scalar_raw_cols[idx]
        scalar_scaled = loaded.scalar_scaled_cols[idx]
        footprint = loaded.footprints[idx]
        if not (np.all(np.isfinite(scalar_scaled)) and np.all(np.isfinite(footprint))):
            raise IncompatibleAssemblyError(
                f"{seg}: non-finite values in scalar_scaled or footprint for a sample_valid "
                "row - refusing to hand non-finite inputs to any model"
            )

        segments[seg] = AssembledSegment(
            segment=seg,
            candle_start_ms=starts,
            decision_time_ms=decision_time_col[mask],
            scalar_raw=scalar_raw,
            scalar_scaled=scalar_scaled,
            footprint=footprint,
            label=label_col[mask],
        )

    return AssembledDataset(
        symbol=symbol,
        fold_id=loaded.fold_definition["fold_id"],
        fold_artifact_id=fold_artifact_id,
        feature_artifact_id=feature_artifact_id,
        class_order=list(class_order),
        scalar_feature_names=list(SCALAR_FEATURE_NAMES),
        footprint_shape=tuple(loaded.footprints.shape[1:]),
        segments=segments,
    )


def assemble_sequence_dataset(
    symbol: str,
    fold_artifact_id: str,
    feature_artifact_id: str,
    class_order: list[str],
    sequence_length: int,
    *,
    reject_sequences_with_invalid_candles: bool = True,
    datasets_root: Path = DATASETS_ROOT,
    features_root: Path = FEATURES_ROOT,
    fold_definition_filename: str = FOLD_DEFINITION_FILENAME,
) -> AssembledSequenceDataset:
    """Milestone 6: windows T=sequence_length consecutive candles ending at each decision
    candle. A sample is included only if sample_valid AND valid_run_length >= T (the fold's
    own causal-history bookkeeping - see src.features.history_state) - guaranteeing T
    consecutive is_valid candles exist without gaps immediately before/at the decision point.
    HOLDOUT is never assembled, same guarantee as assemble_single_candle_dataset (see module
    docstring). `fold_definition_filename` lets Milestone 8's frozen_candidate training stage
    point this at a final-fold artifact's FINAL_FOLD_DEFINITION_FILENAME instead of the default
    dev-fold FOLD_DEFINITION_FILENAME - this changes nothing about which segments are ever
    visited (still never HOLDOUT), only which definition file is read for provenance/fold_id."""
    if sequence_length < 1:
        raise ValueError(f"sequence_length must be >= 1, got {sequence_length}")

    loaded = load_and_validate_fold_feature_artifacts(
        symbol, fold_artifact_id, feature_artifact_id, datasets_root, features_root,
        fold_definition_filename=fold_definition_filename)
    sample_index = loaded.sample_index
    segment_col = sample_index.column("segment").to_numpy(zero_copy_only=False)
    sample_valid_col = sample_index.column("sample_valid").to_numpy(zero_copy_only=False)
    run_length_col = sample_index.column("valid_run_length").to_numpy(zero_copy_only=False)
    decision_start_col = sample_index.column("decision_candle_start_ms").to_numpy(zero_copy_only=False)
    decision_time_col = sample_index.column("decision_time_ms").to_numpy(zero_copy_only=False)
    label_col = sample_index.column("label").to_numpy(zero_copy_only=False)
    # Milestone 7: the label artifact's own barrier/excursion fields, carried through under
    # the exact same mask as everything else above so they stay perfectly row-aligned.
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

    segments: dict[str, AssembledSequenceSegment] = {}
    for seg in ASSEMBLED_SEGMENTS:  # HOLDOUT is never in this tuple - see module docstring
        mask = sample_valid_col & (segment_col == seg) & (run_length_col >= sequence_length)
        starts = decision_start_col[mask]
        n = len(starts)
        if n == 0:
            segments[seg] = AssembledSequenceSegment(
                segment=seg, candle_start_ms=starts, decision_time_ms=decision_time_col[mask],
                scalar_scaled=np.zeros((0, sequence_length, num_scalars), dtype=np.float32),
                footprint=np.zeros((0, sequence_length, *footprint_shape), dtype=np.float32),
                label=label_col[mask],
                entry_reference_price=entry_price_col[mask], entry_reference_time_ms=entry_time_col[mask],
                upper_price=upper_price_col[mask], lower_price=lower_price_col[mask],
                max_favorable_excursion_bps=mfe_col[mask], max_adverse_excursion_bps=mae_col[mask],
                return_at_time_barrier_bps=ret_tb_col[mask], label_end_time_ms=label_end_col[mask],
            )
            continue

        end_idx = grid_index_for(starts, loaded, seg)
        # Sequence window is [end_idx - T + 1, end_idx] inclusive, T consecutive grid rows.
        window_idx = end_idx[:, None] + np.arange(-(sequence_length - 1), 1)[None, :]  # [n, T]
        if window_idx.min() < 0:
            raise IncompatibleAssemblyError(
                f"{seg}: a sequence window reaches before the feature artifact's grid start - "
                "valid_run_length should have prevented this (fold/feature artifact mismatch?)"
            )

        if not np.all(loaded.feature_is_valid[end_idx]) or not np.all(loaded.feature_warmup[end_idx]):
            raise IncompatibleAssemblyError(
                f"{seg}: sample_valid=True in the fold artifact but the feature artifact "
                "marks the decision candle as invalid or warm-up-incomplete"
            )
        if reject_sequences_with_invalid_candles and not np.all(loaded.feature_is_valid[window_idx]):
            raise IncompatibleAssemblyError(
                f"{seg}: a sequence window contains a feature-artifact-invalid candle despite "
                "valid_run_length >= T - fold/feature artifacts disagree on candle validity"
            )

        scalar_scaled = loaded.scalar_scaled_cols[window_idx].astype(np.float32)  # [n, T, 16]
        footprint = loaded.footprints[window_idx].astype(np.float32)              # [n, T, 2, 65]
        if not (np.all(np.isfinite(scalar_scaled)) and np.all(np.isfinite(footprint))):
            raise IncompatibleAssemblyError(
                f"{seg}: non-finite values in scalar_scaled or footprint for a sample_valid "
                "sequence - refusing to hand non-finite inputs to any model"
            )

        segments[seg] = AssembledSequenceSegment(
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

    return AssembledSequenceDataset(
        symbol=symbol,
        fold_id=loaded.fold_definition["fold_id"],
        fold_artifact_id=fold_artifact_id,
        feature_artifact_id=feature_artifact_id,
        class_order=list(class_order),
        scalar_feature_names=list(SCALAR_FEATURE_NAMES),
        footprint_shape=footprint_shape,
        sequence_length=sequence_length,
        segments=segments,
    )
