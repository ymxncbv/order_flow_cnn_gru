"""PurgedFoldBuilder (Milestone 4; systemplan.txt section 18 + FR-D/FR-E).

Combines one fold's window plan with the built label artifact and candle validity to produce
final sample membership:

  segment assignment   by decision_time (candle_end_ms): fit / inner_calibration /
                       outer_evaluation / HOLDOUT (FR-E: everything at/after holdout_start).
  purging (18.2)       by ACTUAL label_end_time, never fixed row counts: a sample in any
                       earlier segment whose label interval reaches into a later protected
                       period is purged. label_end_time_ms is the farthest timestamp the
                       label scan actually consulted (barrier-hit time or the time-barrier
                       record) - per the Milestone 2 review's extension of 28.7, purging uses
                       the farthest timestamp consulted, and nothing in the label builder
                       scans past label_end_time_ms.
  embargo (18.3)       optional strict mode: additionally drop samples whose decision_time
                       falls within embargo_candles * interval before a later boundary.
  HOLDOUT sealing      holdout membership is a first-class column in the sample-index schema,
                       so every downstream consumer filters on it structurally - the API layer
                       additionally refuses to aggregate anything target-dependent over it.

Two fail-closed gates run at build time, both fatal:
  - label-time test (28.6): decision_time <= entry_reference_time < label_end_time for every
    valid included sample (re-checked here even though the label artifact validated it).
  - split-leakage test (28.7): max(label_end_time of retained samples in every earlier
    segment) < min(decision_time of every later protected segment). Automatic and fatal.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.artifacts import (
    clear_orphan_staging,
    ensure_valid_bundle_or_quarantine,
    publish_atomically,
    staging_dir_for,
)
from src.common.hashing import file_sha256, short_hash
from src.common.paths import CANDLES_ROOT, DATASETS_ROOT, LABELS_ROOT
from src.features.build import load_candles_for_range
from src.features.window_planner import FoldWindow
from src.labels.build import LABEL_CONFIG_FILENAME, LABELS_FILENAME, label_artifact_dir

SAMPLE_INDEX_FILENAME = "sample_index.parquet"
FOLD_DEFINITION_FILENAME = "fold_definition.json"
LEAKAGE_REPORT_FILENAME = "leakage_report.json"
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"

SEGMENT_FIT = "fit"
SEGMENT_INNER = "inner_calibration"
SEGMENT_OUTER = "outer_evaluation"
SEGMENT_HOLDOUT = "holdout"
# Ordered protected periods: each later segment is protected from every earlier one.
_SEGMENT_ORDER = [SEGMENT_FIT, SEGMENT_INNER, SEGMENT_OUTER, SEGMENT_HOLDOUT]


class SplitLeakageError(RuntimeError):
    """systemplan.txt 28.7: automatic and fatal - a retained sample's label interval reaches
    into a later protected period. Indicates a purge bug; never a warning."""


class LabelTimeError(RuntimeError):
    """systemplan.txt 28.6 violated for an included sample."""


class IncompatibleArtifactsError(RuntimeError):
    """The label artifact does not match the requested fold construction (wrong symbol,
    interval, insufficient range, unsorted/duplicated rows, off-grid decision candles, or
    malformed windows). Without these checks a partially-covering label artifact could
    produce a plausible-looking fold with silently missing rows."""


class FoldArtifactValidationError(RuntimeError):
    """The staged fold bundle failed reload/semantic validation - never published."""


@dataclass
class FoldBuildResult:
    artifact_id: str
    fold_id: int
    sample_index_path: str
    fold_definition_path: str
    leakage_report_path: str
    segment_counts: dict = field(default_factory=dict)
    purged_counts: dict = field(default_factory=dict)
    reused_existing: bool = False


def fold_artifact_dir(datasets_root: Path, symbol: str, artifact_id: str) -> Path:
    return datasets_root / f"symbol={symbol}" / f"artifact={artifact_id}"


def compute_fold_artifact_id(label_artifact_id: str, fold: FoldWindow, holdout_start_ms: int,
                              holdout_end_ms: int, embargo_candles: int, interval_ms: int,
                              minimum_warmup_candles: int, code_version: str) -> str:
    return short_hash({
        "label_artifact_id": label_artifact_id,
        "fold_window": asdict(fold),
        "holdout": [holdout_start_ms, holdout_end_ms],
        "embargo_candles": embargo_candles,
        "interval_ms": interval_ms,
        "minimum_warmup_candles": minimum_warmup_candles,
        "code_version": code_version,
    })


def _assign_segments(decision_time: np.ndarray, fold: FoldWindow,
                      holdout_start_ms: int, holdout_end_ms: int) -> np.ndarray:
    segment = np.full(len(decision_time), "none", dtype=object)
    segment[(decision_time >= fold.fit_start_ms) & (decision_time < fold.fit_end_ms)] = SEGMENT_FIT
    segment[(decision_time >= fold.inner_calibration_start_ms)
            & (decision_time < fold.inner_calibration_end_ms)] = SEGMENT_INNER
    segment[(decision_time >= fold.outer_evaluation_start_ms)
            & (decision_time < fold.outer_evaluation_end_ms)] = SEGMENT_OUTER
    # FR-E: holdout wins over any overlap and covers [holdout_start, holdout_end).
    segment[(decision_time >= holdout_start_ms) & (decision_time < holdout_end_ms)] = SEGMENT_HOLDOUT
    return segment


def _segment_boundaries(fold: FoldWindow, holdout_start_ms: int) -> dict[str, int]:
    """Start timestamp of each protected period, i.e. the boundary that samples in every
    earlier segment must not reach across with their label interval."""
    return {
        SEGMENT_INNER: fold.inner_calibration_start_ms,
        SEGMENT_OUTER: fold.outer_evaluation_start_ms,
        SEGMENT_HOLDOUT: holdout_start_ms,
    }


def build_purged_fold(
    symbol: str,
    fold: FoldWindow,
    holdout_start_ms: int,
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
) -> FoldBuildResult:
    artifact_id = compute_fold_artifact_id(label_artifact_id, fold, holdout_start_ms,
                                            holdout_end_ms, embargo_candles, interval_ms,
                                            minimum_warmup_candles, code_version)
    final_dir = fold_artifact_dir(datasets_root, symbol, artifact_id)
    if ensure_valid_bundle_or_quarantine(final_dir, artifact_id):
        definition = json.loads((final_dir / FOLD_DEFINITION_FILENAME).read_text())
        return FoldBuildResult(
            artifact_id=artifact_id, fold_id=fold.fold_id,
            sample_index_path=str(final_dir / SAMPLE_INDEX_FILENAME),
            fold_definition_path=str(final_dir / FOLD_DEFINITION_FILENAME),
            leakage_report_path=str(final_dir / LEAKAGE_REPORT_FILENAME),
            segment_counts=definition["segment_counts"],
            purged_counts=definition["purged_counts"],
            reused_existing=True,
        )

    label_dir = label_artifact_dir(labels_root, symbol, label_artifact_id)
    from src.common.artifacts import verify_bundle
    if not verify_bundle(label_dir, label_artifact_id):
        raise IncompatibleArtifactsError(
            f"label artifact {label_artifact_id} at {label_dir} is missing or fails hash "
            "verification - rebuild it before constructing folds from it"
        )
    labels = pq.read_table(str(label_dir / LABELS_FILENAME))
    label_config = json.loads((label_dir / LABEL_CONFIG_FILENAME).read_text())

    range_end = max(fold.outer_evaluation_end_ms, holdout_end_ms)
    candles = load_candles_for_range(symbol, fold.fit_start_ms, range_end, candles_root)
    candle_start = candles.column("candle_start_ms").to_numpy(zero_copy_only=False)
    is_valid_candle = candles.column("is_valid").to_numpy(zero_copy_only=False)

    _validate_compatibility(symbol, fold, holdout_start_ms, holdout_end_ms, interval_ms,
                             labels, label_config, candle_start)

    # Per-candle causal context needed for sample validity (16.5): warm-up completion and the
    # consecutive-valid run length ending at each candle (lets any sequence length T filter
    # cheaply later: a sample supports T iff valid_run_length >= T). Warm-up uses the SAME
    # shared helper as ScalarFeatureBuilder (Milestone 4 review, blocking fix 2) - the two
    # milestones previously disagreed by one candle. DatasetAssembler (M5) should additionally
    # cross-check against the feature artifact's persisted warmup_complete column.
    from src.features.history_state import causal_history_state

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

    segment = _assign_segments(decision_time, fold, holdout_start_ms, holdout_end_ms)
    boundaries = _segment_boundaries(fold, holdout_start_ms)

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
            # 18.2: purge by actual label interval - the label's information end must stay
            # strictly before every later protected period's start.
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

    # ---- fail-closed gates ----------------------------------------------------------------
    included = sample_valid
    if included.any():
        d, e, le = decision_time[included], entry_time[included], label_end[included]
        if not (np.all(d <= e) and np.all(e < le)):
            raise LabelTimeError("28.6 violated for an included sample (decision<=entry<label_end)")

    leakage_checks = []
    for seg_idx, seg in enumerate(_SEGMENT_ORDER[:-1]):
        seg_included = included & (segment == seg)
        if not seg_included.any():
            continue
        max_label_end = int(label_end[seg_included].max())
        for later_seg in _SEGMENT_ORDER[seg_idx + 1:]:
            later_samples = included & (segment == later_seg) if later_seg != SEGMENT_HOLDOUT \
                else (segment == later_seg)  # holdout is protected even before its samples exist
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
                    f"leakage: max label_end of retained {seg} samples ({max_label_end}) is not "
                    f"strictly before min decision_time of {later_seg} ({later_min_decision})"
                )

    # ---- persist ----------------------------------------------------------------------------
    sample_index = labels.append_column("segment", pa.array(segment.tolist(), type=pa.string()))
    sample_index = sample_index.append_column("purged", pa.array(purged, type=pa.bool_()))
    sample_index = sample_index.append_column("purge_reason", pa.array(purge_reason, type=pa.string()))
    sample_index = sample_index.append_column("warmup_complete", pa.array(warmup_arr, type=pa.bool_()))
    sample_index = sample_index.append_column("valid_run_length", pa.array(run_arr, type=pa.int64()))
    sample_index = sample_index.append_column("sample_valid", pa.array(sample_valid, type=pa.bool_()))
    sample_index = sample_index.append_column(
        "fold_id", pa.array([fold.fold_id] * n, type=pa.int32()))

    # HOLDOUT redaction (Milestone 4 review, blocking fix 3): the public definition carries
    # ONLY the holdout's total row count and its sealed status. Its sample_valid count, purge
    # count, invalid reasons, and class counts must never appear here - the total-vs-valid
    # difference would otherwise reveal the validity split. The sealed rows themselves live
    # only inside sample_index.parquet for the frozen-final-test workflow (Milestone 8).
    segment_counts = {seg: int((included & (segment == seg)).sum())
                       for seg in (SEGMENT_FIT, SEGMENT_INNER, SEGMENT_OUTER)}
    holdout_report = {"total_rows": int((segment == SEGMENT_HOLDOUT).sum()), "sealed": True}
    purged_counts: dict[str, int] = {}
    for j, reason in enumerate(purge_reason):
        if reason and segment[j] != SEGMENT_HOLDOUT:
            purged_counts[reason] = purged_counts.get(reason, 0) + 1

    definition = {
        "symbol": symbol,
        "artifact_id": artifact_id,
        "fold_id": fold.fold_id,
        "label_artifact_id": label_artifact_id,
        "label_config_hash": label_config["label_config_hash"],
        "fold_window": asdict(fold),
        "holdout_start_ms": holdout_start_ms,
        "holdout_end_ms": holdout_end_ms,
        "holdout": holdout_report,
        # Governance (FR-E): this study's holdout was used during pipeline development
        # (aggregate label stats over the full range, incl. this period, were viewed), so it
        # is a development-only simulation - never a scientific final holdout. Milestone 8's
        # study-generation records formalize this.
        "holdout_governance": "development_only_simulation",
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
    (staging / FOLD_DEFINITION_FILENAME).write_text(json.dumps(definition, indent=2, sort_keys=True))
    (staging / LEAKAGE_REPORT_FILENAME).write_text(json.dumps(
        {"checks": leakage_checks, "passed": True}, indent=2, sort_keys=True))

    # Semantic bundle validation BEFORE publication (Milestone 4 review, blocking fix 4) -
    # reloads every file and re-verifies the invariants from disk; staging is retained for
    # diagnosis on failure and nothing reaches the final path.
    _validate_fold_staging(staging, artifact_id, label_artifact_id, expected_rows=n)

    bundle_manifest = {
        "artifact_id": artifact_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": {name: file_sha256(str(staging / name))
                  for name in (SAMPLE_INDEX_FILENAME, FOLD_DEFINITION_FILENAME, LEAKAGE_REPORT_FILENAME)},
    }
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text(json.dumps(bundle_manifest, indent=2, sort_keys=True))
    publish_atomically(staging, final_dir)

    return FoldBuildResult(
        artifact_id=artifact_id, fold_id=fold.fold_id,
        sample_index_path=str(final_dir / SAMPLE_INDEX_FILENAME),
        fold_definition_path=str(final_dir / FOLD_DEFINITION_FILENAME),
        leakage_report_path=str(final_dir / LEAKAGE_REPORT_FILENAME),
        segment_counts=segment_counts,
        purged_counts=purged_counts,
        reused_existing=False,
    )


def _validate_compatibility(symbol: str, fold: FoldWindow, holdout_start_ms: int,
                             holdout_end_ms: int, interval_ms: int, labels: pa.Table,
                             label_config: dict, candle_start: np.ndarray) -> None:
    """Milestone 4 review, blocking fix 5: a label artifact covering only part of the intended
    scope must fail loudly, never yield a plausible-looking fold with silently missing rows."""
    if label_config.get("symbol") != symbol:
        raise IncompatibleArtifactsError(
            f"label artifact symbol {label_config.get('symbol')!r} != requested {symbol!r}")
    label_interval = label_config.get("label_config", {}).get("interval_ms")
    if label_interval != interval_ms:
        raise IncompatibleArtifactsError(
            f"label artifact interval_ms {label_interval} != fold interval_ms {interval_ms}")
    if label_config.get("range_start_ms", 0) > fold.fit_start_ms:
        raise IncompatibleArtifactsError(
            f"label range starts at {label_config.get('range_start_ms')} - after "
            f"fold fit_start_ms {fold.fit_start_ms}")
    if label_config.get("range_end_ms", 0) < holdout_end_ms:
        raise IncompatibleArtifactsError(
            f"label range ends at {label_config.get('range_end_ms')} - before "
            f"holdout_end_ms {holdout_end_ms}")

    # Windows ordered and non-overlapping; holdout non-degenerate.
    bounds = [fold.fit_start_ms, fold.fit_end_ms, fold.inner_calibration_start_ms,
              fold.inner_calibration_end_ms, fold.outer_evaluation_start_ms,
              fold.outer_evaluation_end_ms, holdout_start_ms, holdout_end_ms]
    ordered = (fold.fit_start_ms < fold.fit_end_ms <= fold.inner_calibration_start_ms
               < fold.inner_calibration_end_ms <= fold.outer_evaluation_start_ms
               < fold.outer_evaluation_end_ms <= holdout_start_ms < holdout_end_ms)
    if not ordered:
        raise IncompatibleArtifactsError(f"segment windows are not ordered/disjoint: {bounds}")

    dstarts = labels.column("decision_candle_start_ms").to_numpy(zero_copy_only=False)
    if len(dstarts) == 0:
        raise IncompatibleArtifactsError("label artifact contains zero decision rows")
    if not np.all(np.diff(dstarts) > 0):
        raise IncompatibleArtifactsError("label decision timestamps are not sorted+unique")
    in_grid_scope = (dstarts >= fold.fit_start_ms) & (dstarts < holdout_end_ms)
    grid_set = set(candle_start.tolist())
    missing = [int(s) for s in dstarts[in_grid_scope][:100000] if int(s) not in grid_set]
    if missing:
        raise IncompatibleArtifactsError(
            f"{len(missing)} label decision candle(s) do not map to the loaded candle grid "
            f"(first: {missing[:3]})")


_APPROVED_SEGMENTS = {SEGMENT_FIT, SEGMENT_INNER, SEGMENT_OUTER, SEGMENT_HOLDOUT, "none"}
_ALLOWED_HOLDOUT_REPORT_KEYS = {"total_rows", "sealed"}


def _validate_fold_staging(staging: Path, artifact_id: str, label_artifact_id: str,
                            expected_rows: int) -> None:
    try:
        index = pq.read_table(str(staging / SAMPLE_INDEX_FILENAME))
        definition = json.loads((staging / FOLD_DEFINITION_FILENAME).read_text())
        leakage = json.loads((staging / LEAKAGE_REPORT_FILENAME).read_text())
    except Exception as exc:  # noqa: BLE001
        raise FoldArtifactValidationError(f"staged fold bundle failed to reload: {exc}") from exc

    if index.num_rows != expected_rows:
        raise FoldArtifactValidationError(
            f"sample index rows ({index.num_rows}) != expected ({expected_rows})")
    if definition.get("artifact_id") != artifact_id:
        raise FoldArtifactValidationError("fold_definition artifact_id mismatch")
    if definition.get("label_artifact_id") != label_artifact_id:
        raise FoldArtifactValidationError("fold_definition label_artifact_id mismatch")

    dstarts = index.column("decision_candle_start_ms").to_numpy(zero_copy_only=False)
    dtimes = index.column("decision_time_ms").to_numpy(zero_copy_only=False)
    if len(np.unique(dstarts)) != len(dstarts):
        raise FoldArtifactValidationError("decision_candle_start_ms is not unique")
    if not np.all(np.diff(dtimes) > 0):
        raise FoldArtifactValidationError("decision_time_ms is not monotonically increasing")

    segments = set(index.column("segment").to_pylist())
    if not segments <= _APPROVED_SEGMENTS:
        raise FoldArtifactValidationError(f"unknown segment value(s): {segments - _APPROVED_SEGMENTS}")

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
    # purged_counts must aggregate NON-holdout rows only (a reason string may legitimately
    # name the holdout boundary, e.g. "label_end_reaches_holdout" counting OUTER samples, but
    # no holdout-segment row may contribute). Prove it from the index rather than trusting it:
    purge_reasons = index.column("purge_reason").to_pylist()
    non_holdout_purged = sum(1 for j in range(index.num_rows)
                              if purge_reasons[j] and seg_arr[j] != SEGMENT_HOLDOUT)
    if sum(definition.get("purged_counts", {}).values()) != non_holdout_purged:
        raise FoldArtifactValidationError(
            "purged_counts does not equal the count of purged non-holdout rows - holdout "
            "rows may have leaked into the public purge statistics")
    if not leakage.get("passed") or not all(c.get("ok") for c in leakage.get("checks", [])):
        raise FoldArtifactValidationError("leakage report does not show all checks passed")


def list_fold_reports(datasets_root: Path = DATASETS_ROOT) -> list[dict]:
    from src.common.artifacts import STAGING_PREFIX

    reports = []
    if not datasets_root.exists():
        return reports
    for path in datasets_root.rglob(FOLD_DEFINITION_FILENAME):
        if STAGING_PREFIX in str(path):
            continue
        reports.append(json.loads(path.read_text()))
    return reports


def label_distribution_by_segment(symbol: str, artifact_id: str,
                                   datasets_root: Path = DATASETS_ROOT) -> dict:
    """Per-segment label distribution over included (sample_valid) samples, with the 17.11
    warning conditions evaluated on the FIT segment. The HOLDOUT segment is SEALED (FR-E):
    only its total row count is reported - never its label distribution or validity split -
    and this function is the single place any API reads distributions from."""
    from src.labels.triple_barrier import LABEL_DOWN, LABEL_NEUTRAL, LABEL_UP

    index_path = fold_artifact_dir(datasets_root, symbol, artifact_id) / SAMPLE_INDEX_FILENAME
    table = pq.read_table(str(index_path), columns=["segment", "label", "sample_valid"])
    segment = np.array(table.column("segment").to_pylist(), dtype=object)
    label = table.column("label").to_numpy(zero_copy_only=False)
    sample_valid = table.column("sample_valid").to_numpy(zero_copy_only=False)

    out: dict = {"segments": {}, "warnings": []}
    for seg in (SEGMENT_FIT, SEGMENT_INNER, SEGMENT_OUTER):
        mask = sample_valid & (segment == seg)
        total = int(mask.sum())
        if total == 0:
            out["segments"][seg] = {"count": 0}
            continue
        p_down = float((label[mask] == LABEL_DOWN).sum() / total)
        p_neutral = float((label[mask] == LABEL_NEUTRAL).sum() / total)
        p_up = float((label[mask] == LABEL_UP).sum() / total)
        out["segments"][seg] = {"count": total, "p_down": p_down, "p_neutral": p_neutral, "p_up": p_up}
        if seg == SEGMENT_FIT:
            if p_neutral < 0.15:
                out["warnings"].append(f"NEUTRAL < 15% on fit ({p_neutral:.1%})")
            if p_neutral > 0.70:
                out["warnings"].append(f"NEUTRAL > 70% on fit ({p_neutral:.1%})")
            if p_up < 0.10:
                out["warnings"].append(f"UP < 10% on fit ({p_up:.1%})")
            if p_down < 0.10:
                out["warnings"].append(f"DOWN < 10% on fit ({p_down:.1%})")
    out["segments"][SEGMENT_HOLDOUT] = {"count": int((segment == SEGMENT_HOLDOUT).sum()),
                                          "sealed": True}
    return out
