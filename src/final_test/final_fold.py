"""Milestone 8's final-fold builder (systemplan.txt Phase 8 / FR-D's frozen-model structure).

Deliberately NOT `build_purged_fold` (src.labels.purged_folds): that function requires a real,
non-degenerate `outer_evaluation` window strictly before `holdout_start_ms` (by design, so a
regular dev fold can never be built with a degenerate/silent-mistake outer window) - reusing or
loosening it here would risk the heavily-tested Milestone 4-7 dev-fold path. The frozen
candidate genuinely has only THREE calendar segments: fit -> calibration_tail -> holdout ("purge"
is the SAME label-end-time rule used everywhere else in this project, applied at each boundary -
never a fourth calendar window).

This mirrors build_purged_fold's structure closely (segment assignment, purge-by-actual-label-
end-time, fail-closed label-time/leakage gates, HOLDOUT redaction, stage->validate->publish) but
deliberately reuses the EXACT SAME segment string constants (SEGMENT_FIT, SEGMENT_INNER,
SEGMENT_HOLDOUT) from src.labels.purged_folds - never SEGMENT_OUTER - so that
src.models.dataset.assemble_sequence_dataset (unmodified) works against a final-fold artifact
without any change: its ASSEMBLED_SEGMENTS loop finds real fit/inner_calibration rows, and
"outer_evaluation" naturally comes back empty (already-handled gracefully) because no row is
ever tagged that way, while HOLDOUT stays correctly excluded because it was never in
ASSEMBLED_SEGMENTS to begin with.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.artifacts import (
    clear_orphan_staging,
    ensure_valid_bundle_or_quarantine,
    publish_atomically,
    staging_dir_for,
    verify_bundle,
)
from src.common.hashing import file_sha256, short_hash
from src.common.paths import CANDLES_ROOT, DATASETS_ROOT, LABELS_ROOT
from src.features.build import load_candles_for_range
from src.features.history_state import causal_history_state
from src.features.window_planner import FinalFoldWindow
from src.labels.build import LABEL_CONFIG_FILENAME, LABELS_FILENAME, label_artifact_dir
from src.labels.purged_folds import (
    SAMPLE_INDEX_FILENAME,
    SEGMENT_FIT,
    SEGMENT_HOLDOUT,
    SEGMENT_INNER,
    FoldArtifactValidationError,
    IncompatibleArtifactsError,
    LabelTimeError,
    SplitLeakageError,
)
from src.labels.purged_folds import fold_artifact_dir as _fold_artifact_dir

FINAL_FOLD_DEFINITION_FILENAME = "final_fold_definition.json"
LEAKAGE_REPORT_FILENAME = "leakage_report.json"
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"

# Reuses purged_folds' directory shape (datasets_root/symbol=X/artifact=Y/) - a final-fold
# artifact_id lives in the same namespace as dev-fold artifact_ids (same short_hash collision
# space every other artifact type in this project already trusts), but is never mistaken for
# one because it is published under FINAL_FOLD_DEFINITION_FILENAME, not FOLD_DEFINITION_FILENAME
# - list_fold_reports()'s rglob for the latter never matches a final-fold artifact.
final_fold_artifact_dir = _fold_artifact_dir

_SEGMENT_ORDER = [SEGMENT_FIT, SEGMENT_INNER, SEGMENT_HOLDOUT]
_ALLOWED_HOLDOUT_REPORT_KEYS = {"total_rows", "sealed"}


def compute_final_fold_artifact_id(final_fold_window: FinalFoldWindow, holdout_end_ms: int,
                                    label_artifact_id: str, *, embargo_candles: int,
                                    interval_ms: int, minimum_warmup_candles: int,
                                    code_version: str) -> str:
    return short_hash({
        "final_fold_window": asdict(final_fold_window),
        "holdout_end_ms": holdout_end_ms,
        "label_artifact_id": label_artifact_id,
        "embargo_candles": embargo_candles,
        "interval_ms": interval_ms,
        "minimum_warmup_candles": minimum_warmup_candles,
        "code_version": code_version,
    })


def _final_segment_boundaries(final_fold: FinalFoldWindow) -> dict[str, int]:
    """Start timestamp of each protected period - the boundary that samples in every earlier
    segment must not reach across with their label interval. Factored out (mirroring
    src.labels.purged_folds._segment_boundaries) so a test can independently verify the
    split-leakage check catches a purge-boundary bug rather than merely agreeing with it."""
    return {
        SEGMENT_INNER: final_fold.calibration_tail_start_ms,
        SEGMENT_HOLDOUT: final_fold.calibration_tail_end_ms,
    }


def _assign_final_segments(decision_time: np.ndarray, final_fold: FinalFoldWindow,
                            holdout_end_ms: int) -> np.ndarray:
    segment = np.full(len(decision_time), "none", dtype=object)
    segment[(decision_time >= final_fold.fit_start_ms)
            & (decision_time < final_fold.fit_end_ms)] = SEGMENT_FIT
    segment[(decision_time >= final_fold.calibration_tail_start_ms)
            & (decision_time < final_fold.calibration_tail_end_ms)] = SEGMENT_INNER
    # FR-E: holdout wins over any overlap, exactly like the dev-fold builder.
    segment[(decision_time >= final_fold.calibration_tail_end_ms)
            & (decision_time < holdout_end_ms)] = SEGMENT_HOLDOUT
    return segment


def _validate_final_compatibility(symbol: str, final_fold: FinalFoldWindow, holdout_end_ms: int,
                                   interval_ms: int, labels: pa.Table, label_config: dict,
                                   candle_start: np.ndarray) -> None:
    if label_config.get("symbol") != symbol:
        raise IncompatibleArtifactsError(
            f"label artifact symbol {label_config.get('symbol')!r} != requested {symbol!r}")
    label_interval = label_config.get("label_config", {}).get("interval_ms")
    if label_interval != interval_ms:
        raise IncompatibleArtifactsError(
            f"label artifact interval_ms {label_interval} != final fold interval_ms {interval_ms}")
    if label_config.get("range_start_ms", 0) > final_fold.fit_start_ms:
        raise IncompatibleArtifactsError(
            f"label range starts at {label_config.get('range_start_ms')} - after "
            f"final fold fit_start_ms {final_fold.fit_start_ms}")
    if label_config.get("range_end_ms", 0) < holdout_end_ms:
        raise IncompatibleArtifactsError(
            f"label range ends at {label_config.get('range_end_ms')} - before "
            f"holdout_end_ms {holdout_end_ms}")

    ordered = (final_fold.fit_start_ms < final_fold.fit_end_ms
               <= final_fold.calibration_tail_start_ms < final_fold.calibration_tail_end_ms
               < holdout_end_ms)
    if not ordered:
        raise IncompatibleArtifactsError(
            f"final fold windows are not ordered/disjoint: {asdict(final_fold)}, "
            f"holdout_end_ms={holdout_end_ms}")

    dstarts = labels.column("decision_candle_start_ms").to_numpy(zero_copy_only=False)
    if len(dstarts) == 0:
        raise IncompatibleArtifactsError("label artifact contains zero decision rows")
    if not np.all(np.diff(dstarts) > 0):
        raise IncompatibleArtifactsError("label decision timestamps are not sorted+unique")
    in_grid_scope = (dstarts >= final_fold.fit_start_ms) & (dstarts < holdout_end_ms)
    grid_set = set(candle_start.tolist())
    missing = [int(s) for s in dstarts[in_grid_scope][:100000] if int(s) not in grid_set]
    if missing:
        raise IncompatibleArtifactsError(
            f"{len(missing)} label decision candle(s) do not map to the loaded candle grid "
            f"(first: {missing[:3]})")


def build_final_fold(
    symbol: str,
    final_fold_window: FinalFoldWindow,
    holdout_end_ms: int,
    label_artifact_id: str,
    *,
    embargo_candles: int = 0,
    minimum_warmup_candles: int = 128,
    interval_ms: int = 300_000,
    code_version: str = "v1",
    labels_root: Path = LABELS_ROOT,
    candles_root: Path = CANDLES_ROOT,
    datasets_root: Path = DATASETS_ROOT,
    run_id: str | None = None,
) -> dict:
    """Returns a dict with artifact_id/definition_path/sample_index_path/segment_counts, the
    same shape of information build_purged_fold returns for a dev fold."""
    artifact_id = compute_final_fold_artifact_id(
        final_fold_window, holdout_end_ms, label_artifact_id, embargo_candles=embargo_candles,
        interval_ms=interval_ms, minimum_warmup_candles=minimum_warmup_candles,
        code_version=code_version)
    final_dir = final_fold_artifact_dir(datasets_root, symbol, artifact_id)
    if ensure_valid_bundle_or_quarantine(final_dir, artifact_id):
        definition = json.loads((final_dir / FINAL_FOLD_DEFINITION_FILENAME).read_text())
        return {
            "artifact_id": artifact_id,
            "final_fold_definition_path": str(final_dir / FINAL_FOLD_DEFINITION_FILENAME),
            "sample_index_path": str(final_dir / SAMPLE_INDEX_FILENAME),
            "segment_counts": definition["segment_counts"],
            "purged_counts": definition["purged_counts"],
            "reused_existing": True,
        }

    label_dir = label_artifact_dir(labels_root, symbol, label_artifact_id)
    if not verify_bundle(label_dir, label_artifact_id):
        raise IncompatibleArtifactsError(
            f"label artifact {label_artifact_id} at {label_dir} is missing or fails hash "
            "verification - rebuild it before constructing the final fold from it"
        )
    labels = pq.read_table(str(label_dir / LABELS_FILENAME))
    label_config = json.loads((label_dir / LABEL_CONFIG_FILENAME).read_text())

    candles = load_candles_for_range(symbol, final_fold_window.fit_start_ms, holdout_end_ms,
                                      candles_root)
    candle_start = candles.column("candle_start_ms").to_numpy(zero_copy_only=False)
    is_valid_candle = candles.column("is_valid").to_numpy(zero_copy_only=False)

    _validate_final_compatibility(symbol, final_fold_window, holdout_end_ms, interval_ms,
                                   labels, label_config, candle_start)

    warmup_flags, run_length = causal_history_state(is_valid_candle, minimum_warmup_candles)
    warmup_complete_by_start = {
        int(candle_start[k]): bool(warmup_flags[k]) for k in range(len(candle_start))
    }
    run_length_by_start = {int(candle_start[k]): int(run_length[k]) for k in range(len(candle_start))}

    decision_start = labels.column("decision_candle_start_ms").to_numpy(zero_copy_only=False)
    decision_time = labels.column("decision_time_ms").to_numpy(zero_copy_only=False)
    label_valid = labels.column("label_valid").to_numpy(zero_copy_only=False)
    label_end = labels.column("label_end_time_ms").to_numpy(zero_copy_only=False)
    entry_time = labels.column("entry_reference_time_ms").to_numpy(zero_copy_only=False)

    segment = _assign_final_segments(decision_time, final_fold_window, holdout_end_ms)
    boundaries = _final_segment_boundaries(final_fold_window)

    n = len(decision_time)
    purged = np.zeros(n, dtype=bool)
    purge_reason: list[str | None] = [None] * n
    embargo_ms = embargo_candles * interval_ms

    for seg_idx, seg in enumerate(_SEGMENT_ORDER):
        in_seg = segment == seg
        if not in_seg.any():
            continue
        for later_seg in _SEGMENT_ORDER[seg_idx + 1:]:
            boundary = boundaries.get(later_seg)
            if boundary is None:
                continue
            reach = in_seg & label_valid & (label_end >= boundary)
            for j in np.flatnonzero(reach & ~purged):
                purge_reason[j] = f"label_end_reaches_{later_seg}"
            purged |= reach
            if embargo_ms > 0:
                emb = in_seg & (decision_time >= boundary - embargo_ms) & (decision_time < boundary)
                for j in np.flatnonzero(emb & ~purged):
                    purge_reason[j] = f"embargo_before_{later_seg}"
                purged |= emb

    warmup_arr = np.array([warmup_complete_by_start.get(int(s), False) for s in decision_start])
    run_arr = np.array([run_length_by_start.get(int(s), 0) for s in decision_start], dtype=np.int64)
    sample_valid = label_valid & warmup_arr & ~purged & (segment != "none")

    included = sample_valid
    if included.any():
        d, e, le = decision_time[included], entry_time[included], label_end[included]
        if not (np.all(d <= e) and np.all(e < le)):
            raise LabelTimeError("28.6 violated for an included final-fold sample "
                                  "(decision<=entry<label_end)")

    leakage_checks = []
    for seg_idx, seg in enumerate(_SEGMENT_ORDER[:-1]):
        seg_included = included & (segment == seg)
        if not seg_included.any():
            continue
        max_label_end = int(label_end[seg_included].max())
        for later_seg in _SEGMENT_ORDER[seg_idx + 1:]:
            later_samples = included & (segment == later_seg) if later_seg != SEGMENT_HOLDOUT \
                else (segment == later_seg)
            boundary = boundaries.get(later_seg)
            later_min_decision = (int(decision_time[later_samples].min())
                                   if later_samples.any() else boundary)
            check = {
                "earlier_segment": seg, "later_segment": later_seg,
                "max_earlier_label_end_ms": max_label_end,
                "min_later_decision_time_ms": later_min_decision,
                "ok": max_label_end < later_min_decision,
            }
            leakage_checks.append(check)
            if not check["ok"]:
                raise SplitLeakageError(
                    f"final-fold leakage: max label_end of retained {seg} samples "
                    f"({max_label_end}) is not strictly before min decision_time of "
                    f"{later_seg} ({later_min_decision})"
                )

    sample_index = labels.append_column("segment", pa.array(segment.tolist(), type=pa.string()))
    sample_index = sample_index.append_column("purged", pa.array(purged, type=pa.bool_()))
    sample_index = sample_index.append_column("purge_reason", pa.array(purge_reason, type=pa.string()))
    sample_index = sample_index.append_column("warmup_complete", pa.array(warmup_arr, type=pa.bool_()))
    sample_index = sample_index.append_column("valid_run_length", pa.array(run_arr, type=pa.int64()))
    sample_index = sample_index.append_column("sample_valid", pa.array(sample_valid, type=pa.bool_()))
    sample_index = sample_index.append_column("fold_id", pa.array([0] * n, type=pa.int32()))

    segment_counts = {seg: int((included & (segment == seg)).sum())
                       for seg in (SEGMENT_FIT, SEGMENT_INNER)}
    holdout_report = {"total_rows": int((segment == SEGMENT_HOLDOUT).sum()), "sealed": True}
    purged_counts: dict[str, int] = {}
    for j, reason in enumerate(purge_reason):
        if reason and segment[j] != SEGMENT_HOLDOUT:
            purged_counts[reason] = purged_counts.get(reason, 0) + 1

    definition = {
        "symbol": symbol,
        "artifact_id": artifact_id,
        # No fold_id concept for the final candidate (there is exactly one, ever, per study
        # generation) - 0 is a placeholder purely so the shared dataset-assembly loader (which
        # reads fold_definition["fold_id"] generically for both dev and final folds) has a value.
        "fold_id": 0,
        "label_artifact_id": label_artifact_id,
        "label_config_hash": label_config["label_config_hash"],
        "fold_window": asdict(final_fold_window),
        "holdout_start_ms": final_fold_window.calibration_tail_end_ms,
        "holdout_end_ms": holdout_end_ms,
        "holdout": holdout_report,
        "holdout_governance": "frozen_final_test_candidate",
        "embargo_candles": embargo_candles,
        "minimum_warmup_candles": minimum_warmup_candles,
        "code_version": code_version,
        "segment_counts": segment_counts,
        "purged_counts": purged_counts,
    }

    symbol_dir = datasets_root / f"symbol={symbol}"
    clear_orphan_staging(symbol_dir, artifact_id)
    staging = staging_dir_for(symbol_dir, artifact_id, run_id)
    staging.mkdir(parents=True)
    pq.write_table(sample_index, staging / SAMPLE_INDEX_FILENAME, compression="zstd")
    (staging / FINAL_FOLD_DEFINITION_FILENAME).write_text(json.dumps(definition, indent=2, sort_keys=True))
    (staging / LEAKAGE_REPORT_FILENAME).write_text(json.dumps(
        {"checks": leakage_checks, "passed": True}, indent=2, sort_keys=True))

    _validate_final_fold_staging(staging, artifact_id, label_artifact_id, expected_rows=n)

    bundle_manifest = {
        "artifact_id": artifact_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": {name: file_sha256(str(staging / name))
                  for name in (SAMPLE_INDEX_FILENAME, FINAL_FOLD_DEFINITION_FILENAME,
                               LEAKAGE_REPORT_FILENAME)},
    }
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text(json.dumps(bundle_manifest, indent=2, sort_keys=True))
    publish_atomically(staging, final_dir)

    return {
        "artifact_id": artifact_id,
        "final_fold_definition_path": str(final_dir / FINAL_FOLD_DEFINITION_FILENAME),
        "sample_index_path": str(final_dir / SAMPLE_INDEX_FILENAME),
        "segment_counts": segment_counts,
        "purged_counts": purged_counts,
        "reused_existing": False,
    }


def _validate_final_fold_staging(staging: Path, artifact_id: str, label_artifact_id: str,
                                  expected_rows: int) -> None:
    try:
        index = pq.read_table(str(staging / SAMPLE_INDEX_FILENAME))
        definition = json.loads((staging / FINAL_FOLD_DEFINITION_FILENAME).read_text())
        leakage = json.loads((staging / LEAKAGE_REPORT_FILENAME).read_text())
    except Exception as exc:  # noqa: BLE001
        raise FoldArtifactValidationError(f"staged final-fold bundle failed to reload: {exc}") from exc

    if index.num_rows != expected_rows:
        raise FoldArtifactValidationError(
            f"sample index rows ({index.num_rows}) != expected ({expected_rows})")
    if definition.get("artifact_id") != artifact_id:
        raise FoldArtifactValidationError("final_fold_definition artifact_id mismatch")
    if definition.get("label_artifact_id") != label_artifact_id:
        raise FoldArtifactValidationError("final_fold_definition label_artifact_id mismatch")

    dstarts = index.column("decision_candle_start_ms").to_numpy(zero_copy_only=False)
    dtimes = index.column("decision_time_ms").to_numpy(zero_copy_only=False)
    if len(np.unique(dstarts)) != len(dstarts):
        raise FoldArtifactValidationError("decision_candle_start_ms is not unique")
    if not np.all(np.diff(dtimes) > 0):
        raise FoldArtifactValidationError("decision_time_ms is not monotonically increasing")

    approved_segments = {SEGMENT_FIT, SEGMENT_INNER, SEGMENT_HOLDOUT, "none"}
    segments = set(index.column("segment").to_pylist())
    if not segments <= approved_segments:
        raise FoldArtifactValidationError(f"unknown segment value(s): {segments - approved_segments}")

    sample_valid = index.column("sample_valid").to_numpy(zero_copy_only=False)
    label_valid = index.column("label_valid").to_numpy(zero_copy_only=False)
    warmup = index.column("warmup_complete").to_numpy(zero_copy_only=False)
    purged = index.column("purged").to_numpy(zero_copy_only=False)
    seg_arr = np.array(index.column("segment").to_pylist(), dtype=object)
    implied = label_valid & warmup & ~purged & (seg_arr != "none")
    if np.any(sample_valid & ~implied):
        raise FoldArtifactValidationError(
            "sample_valid does not imply label_valid & warmup_complete & ~purged & segment!=none")

    holdout_report = definition.get("holdout", {})
    if set(holdout_report.keys()) != _ALLOWED_HOLDOUT_REPORT_KEYS or holdout_report.get("sealed") is not True:
        raise FoldArtifactValidationError(
            f"holdout report must be exactly {{total_rows, sealed=true}}, got {holdout_report}")
    if any("holdout" in k for k in definition.get("segment_counts", {})):
        raise FoldArtifactValidationError("segment_counts must not contain holdout-derived keys")
    purge_reasons = index.column("purge_reason").to_pylist()
    non_holdout_purged = sum(1 for j in range(index.num_rows)
                              if purge_reasons[j] and seg_arr[j] != SEGMENT_HOLDOUT)
    if sum(definition.get("purged_counts", {}).values()) != non_holdout_purged:
        raise FoldArtifactValidationError(
            "purged_counts does not equal the count of purged non-holdout rows - holdout "
            "rows may have leaked into the public purge statistics")
    if not leakage.get("passed") or not all(c.get("ok") for c in leakage.get("checks", [])):
        raise FoldArtifactValidationError("leakage report does not show all checks passed")


def list_final_fold_reports(datasets_root: Path = DATASETS_ROOT) -> list[dict]:
    from src.common.artifacts import STAGING_PREFIX

    reports = []
    if not datasets_root.exists():
        return reports
    for path in datasets_root.rglob(FINAL_FOLD_DEFINITION_FILENAME):
        if STAGING_PREFIX in str(path):
            continue
        reports.append(json.loads(path.read_text()))
    return reports
