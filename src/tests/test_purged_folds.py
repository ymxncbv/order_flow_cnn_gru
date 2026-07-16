import json
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.features.window_planner import FoldWindow
from src.labels.build import LABEL_CONFIG_FILENAME, LABELS_FILENAME
from src.labels.purged_folds import (
    SEGMENT_FIT,
    SEGMENT_HOLDOUT,
    SEGMENT_INNER,
    SEGMENT_OUTER,
    SplitLeakageError,
    build_purged_fold,
    label_distribution_by_segment,
)

INTERVAL_MS = 300_000
T0 = 1_622_505_600_000  # aligned base

# Compact synthetic world: fit = candles 0-99, inner = 100-149, outer = 150-199,
# holdout = 200-249. All timestamps on the 5-minute grid.
FIT_START = T0
FIT_END = T0 + 100 * INTERVAL_MS
INNER_END = T0 + 150 * INTERVAL_MS
OUTER_END = T0 + 200 * INTERVAL_MS
HOLDOUT_END = T0 + 250 * INTERVAL_MS

FOLD = FoldWindow(fold_id=1, fit_start_ms=FIT_START, fit_end_ms=FIT_END,
                   inner_calibration_start_ms=FIT_END, inner_calibration_end_ms=INNER_END,
                   outer_evaluation_start_ms=INNER_END, outer_evaluation_end_ms=OUTER_END)


def _make_label_artifact(tmp_path, horizon_candles=3):
    """Synthetic label artifact: every candle valid, label alternates, label_end =
    entry + horizon (well-behaved; no boundary reach unless near a boundary)."""
    n = 250
    starts = np.array([T0 + k * INTERVAL_MS for k in range(n)], dtype=np.int64)
    ends = starts + INTERVAL_MS
    entry = ends + 1500
    label_end = entry + horizon_candles * INTERVAL_MS
    labels_table = pa.table({
        "decision_candle_start_ms": pa.array(starts, type=pa.int64()),
        "decision_time_ms": pa.array(ends, type=pa.int64()),
        "label": pa.array((np.arange(n) % 3).astype(np.int8), type=pa.int8()),
        "label_valid": pa.array([True] * n, type=pa.bool_()),
        "invalid_reason": pa.array([None] * n, type=pa.string()),
        "entry_reference_price": pa.array([100.0] * n, type=pa.float64()),
        "entry_reference_time_ms": pa.array(entry, type=pa.int64()),
        "entry_reference_agg_trade_id": pa.array(range(n), type=pa.int64()),
        "barrier_bps": pa.array([20.0] * n, type=pa.float64()),
        "upper_price": pa.array([100.2] * n, type=pa.float64()),
        "lower_price": pa.array([99.8] * n, type=pa.float64()),
        "time_barrier_ms": pa.array(label_end, type=pa.int64()),
        "first_hit_time_ms": pa.array([-1] * n, type=pa.int64()),
        "first_hit_agg_trade_id": pa.array([-1] * n, type=pa.int64()),
        "time_to_hit_ms": pa.array([-1] * n, type=pa.int64()),
        "label_end_time_ms": pa.array(label_end, type=pa.int64()),
        "max_favorable_excursion_bps": pa.array([5.0] * n, type=pa.float64()),
        "max_adverse_excursion_bps": pa.array([5.0] * n, type=pa.float64()),
        "return_at_time_barrier_bps": pa.array([1.0] * n, type=pa.float64()),
    })
    artifact_id = "testlabelart"
    label_dir = tmp_path / "labels" / "symbol=TEST" / f"artifact={artifact_id}"
    label_dir.mkdir(parents=True)
    pq.write_table(labels_table, label_dir / LABELS_FILENAME)
    (label_dir / LABEL_CONFIG_FILENAME).write_text(json.dumps({
        "artifact_id": artifact_id, "label_config_hash": "abc",
        "symbol": "TEST", "range_start_ms": T0, "range_end_ms": HOLDOUT_END,
        "label_config": {"interval_ms": INTERVAL_MS},
        "decision_candle_count": n, "valid_label_count": n,
        "same_ms_opposite_barrier_count": 0,
    }))
    _write_label_manifest(label_dir, artifact_id)
    return artifact_id


def _write_label_manifest(label_dir, artifact_id):
    from src.common.hashing import file_sha256
    (label_dir / "artifact_manifest.json").write_text(json.dumps({
        "artifact_id": artifact_id,
        "files": {name: file_sha256(str(label_dir / name))
                  for name in (LABELS_FILENAME, LABEL_CONFIG_FILENAME)},
    }))


def _fake_candles(n=250):
    starts = np.array([T0 + k * INTERVAL_MS for k in range(n)], dtype=np.int64)
    return pa.table({
        "candle_start_ms": pa.array(starts, type=pa.int64()),
        "is_valid": pa.array([True] * n, type=pa.bool_()),
    })


def _build(tmp_path, label_artifact_id, embargo=0, warmup=10):
    with mock.patch("src.labels.purged_folds.load_candles_for_range", return_value=_fake_candles()):
        return build_purged_fold(
            "TEST", FOLD, OUTER_END, HOLDOUT_END, label_artifact_id,
            embargo_candles=embargo, minimum_warmup_candles=warmup, interval_ms=INTERVAL_MS,
            labels_root=tmp_path / "labels", candles_root=tmp_path / "candles",
            datasets_root=tmp_path / "datasets", run_id="t",
        )


def _index(result):
    return pq.read_table(result.sample_index_path).to_pydict()


def test_segments_assigned_and_holdout_tagged(tmp_path):
    aid = _make_label_artifact(tmp_path)
    result = _build(tmp_path, aid)
    d = _index(result)
    seg = d["segment"]
    starts = d["decision_candle_start_ms"]
    by_candle = {(s - T0) // INTERVAL_MS: g for s, g in zip(starts, seg)}
    assert by_candle[50] == SEGMENT_FIT
    assert by_candle[120] == SEGMENT_INNER
    assert by_candle[170] == SEGMENT_OUTER
    assert by_candle[220] == SEGMENT_HOLDOUT
    # candle 99's decision_time == FIT_END boundary -> first candle of inner window
    assert by_candle[99] == SEGMENT_INNER


def test_purge_by_actual_label_end(tmp_path):
    # horizon 3 candles: fit samples whose label_end reaches inner_calibration_start must be
    # purged. label_end(k) = end(k)+1500+3*interval; reaches FIT_END when k >= 96.
    aid = _make_label_artifact(tmp_path, horizon_candles=3)
    result = _build(tmp_path, aid)
    d = _index(result)
    by_candle = {(s - T0) // INTERVAL_MS: (p, r, v) for s, p, r, v in zip(
        d["decision_candle_start_ms"], d["purged"], d["purge_reason"], d["sample_valid"])}
    assert by_candle[95] == (False, None, True)
    for k in (96, 97, 98):
        purged, reason, valid = by_candle[k]
        assert purged and reason == "label_end_reaches_inner_calibration" and not valid
    assert result.purged_counts["label_end_reaches_inner_calibration"] >= 3


def test_warmup_excludes_early_samples(tmp_path):
    aid = _make_label_artifact(tmp_path)
    result = _build(tmp_path, aid, warmup=10)
    d = _index(result)
    by_candle = {(s - T0) // INTERVAL_MS: v for s, v in zip(
        d["decision_candle_start_ms"], d["sample_valid"])}
    assert by_candle[5] is False   # only 6 valid candles seen - warmup incomplete
    assert by_candle[15] is True


def test_embargo_purges_boundary_zone(tmp_path):
    aid = _make_label_artifact(tmp_path, horizon_candles=1)
    result = _build(tmp_path, aid, embargo=5)
    d = _index(result)
    by_candle = {(s - T0) // INTERVAL_MS: (p, r) for s, p, r in zip(
        d["decision_candle_start_ms"], d["purged"], d["purge_reason"])}
    # candles 95-99 fall in the 5-candle embargo zone before inner (decision times 96..100 * interval)
    purged_by_embargo = [k for k, (p, r) in by_candle.items()
                          if p and r and r.startswith("embargo")]
    assert len(purged_by_embargo) > 0


def test_leakage_gate_catches_broken_purge(tmp_path):
    # The leakage gate (28.7) exists to catch PURGE BUGS - a correct purge never trips it (the
    # overlapping-window case is repaired by assignment order + purge). So sabotage the purge:
    # patch the boundary lookup to report boundaries 5 candles too late, simulating an
    # under-purging bug. Fit samples whose labels reach into inner then survive purging, and
    # the (independent) leakage check must catch them fatally.
    aid = _make_label_artifact(tmp_path, horizon_candles=3)
    from src.labels.purged_folds import _segment_boundaries as real_boundaries

    def buggy_boundaries(fold, holdout_start_ms):
        return {seg: b + 5 * INTERVAL_MS for seg, b in real_boundaries(fold, holdout_start_ms).items()}

    with mock.patch("src.labels.purged_folds.load_candles_for_range", return_value=_fake_candles()):
        with mock.patch("src.labels.purged_folds._segment_boundaries", side_effect=buggy_boundaries):
            with pytest.raises(SplitLeakageError):
                build_purged_fold(
                    "TEST", FOLD, OUTER_END, HOLDOUT_END, aid,
                    minimum_warmup_candles=10, interval_ms=INTERVAL_MS,
                    labels_root=tmp_path / "labels", candles_root=tmp_path / "candles",
                    datasets_root=tmp_path / "datasets", run_id="t2",
                )


def test_distribution_report_seals_holdout(tmp_path):
    aid = _make_label_artifact(tmp_path)
    result = _build(tmp_path, aid)
    dist = label_distribution_by_segment("TEST", result.artifact_id,
                                          datasets_root=tmp_path / "datasets")
    assert "p_up" in dist["segments"][SEGMENT_FIT]
    assert dist["segments"][SEGMENT_HOLDOUT]["sealed"] is True
    assert "p_up" not in dist["segments"][SEGMENT_HOLDOUT]
    assert "p_down" not in dist["segments"][SEGMENT_HOLDOUT]


def test_distribution_warnings_on_skew(tmp_path):
    # All-UP labels -> NEUTRAL < 15% and DOWN < 10% warnings must fire.
    aid = _make_label_artifact(tmp_path)
    label_dir = tmp_path / "labels" / "symbol=TEST" / f"artifact={aid}"
    t = pq.read_table(label_dir / LABELS_FILENAME)
    t = t.set_column(t.schema.get_field_index("label"), "label",
                      pa.array([2] * t.num_rows, type=pa.int8()))
    pq.write_table(t, label_dir / LABELS_FILENAME)
    _write_label_manifest(label_dir, aid)  # keep hashes consistent with the rewrite

    result = _build(tmp_path, aid)
    dist = label_distribution_by_segment("TEST", result.artifact_id,
                                          datasets_root=tmp_path / "datasets")
    assert any("NEUTRAL < 15%" in w for w in dist["warnings"])
    assert any("DOWN < 10%" in w for w in dist["warnings"])


def test_idempotent_rebuild_reuses_artifact(tmp_path):
    aid = _make_label_artifact(tmp_path)
    first = _build(tmp_path, aid)
    second = _build(tmp_path, aid)
    assert second.reused_existing
    assert second.artifact_id == first.artifact_id


def _forbidden_holdout_keys(obj, path=""):
    """Recursively collect any holdout-derived field outside the allowed {total_rows, sealed}
    report (Milestone 4 review, blocking fix 3)."""
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            # "label_end_reaches_holdout" purge reasons count NON-holdout (outer) samples only
            # - the fold validator proves this from the sample index at publish time - and the
            # boundary timestamps are public window-plan values, so both are whitelisted.
            allowed = ("holdout_start_ms", "holdout_end_ms", "holdout", "holdout_governance",
                        "label_end_reaches_holdout", "embargo_before_holdout")
            if "holdout" in str(k).lower() and k not in allowed:
                bad.append(p)
            if k == "holdout" and isinstance(v, dict):
                extra = set(v.keys()) - {"total_rows", "sealed"}
                if extra:
                    bad.append(f"{p}:{sorted(extra)}")
                continue
            bad.extend(_forbidden_holdout_keys(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_forbidden_holdout_keys(v, f"{path}[{i}]"))
    return bad


def test_fold_definition_redacts_holdout_validity(tmp_path):
    aid = _make_label_artifact(tmp_path)
    result = _build(tmp_path, aid)
    definition = json.loads(open(result.fold_definition_path).read())
    assert definition["holdout"] == {"total_rows": 50, "sealed": True}
    assert "holdout" not in definition["segment_counts"]
    assert "holdout_total_rows" not in definition["segment_counts"]
    assert definition["holdout_governance"] == "development_only_simulation"
    assert _forbidden_holdout_keys(definition) == []


def test_distribution_response_redacts_holdout(tmp_path):
    aid = _make_label_artifact(tmp_path)
    result = _build(tmp_path, aid)
    dist = label_distribution_by_segment("TEST", result.artifact_id,
                                          datasets_root=tmp_path / "datasets")
    holdout = dist["segments"]["holdout"]
    assert set(holdout.keys()) == {"count", "sealed"}


def test_incompatible_symbol_fails(tmp_path):
    aid = _make_label_artifact(tmp_path)
    cfg_path = tmp_path / "labels" / "symbol=TEST" / f"artifact={aid}" / LABEL_CONFIG_FILENAME
    cfg = json.loads(cfg_path.read_text())
    cfg["symbol"] = "OTHER"
    cfg_path.write_text(json.dumps(cfg))
    _write_label_manifest(cfg_path.parent, aid)
    from src.labels.purged_folds import IncompatibleArtifactsError
    with mock.patch("src.labels.purged_folds.load_candles_for_range", return_value=_fake_candles()):
        with pytest.raises(IncompatibleArtifactsError):
            build_purged_fold("TEST", FOLD, OUTER_END, HOLDOUT_END, aid,
                               minimum_warmup_candles=10, interval_ms=INTERVAL_MS,
                               labels_root=tmp_path / "labels", candles_root=tmp_path / "c",
                               datasets_root=tmp_path / "datasets", run_id="x")


def test_insufficient_label_range_fails(tmp_path):
    aid = _make_label_artifact(tmp_path)
    cfg_path = tmp_path / "labels" / "symbol=TEST" / f"artifact={aid}" / LABEL_CONFIG_FILENAME
    cfg = json.loads(cfg_path.read_text())
    cfg["range_end_ms"] = OUTER_END  # ends before holdout_end -> incomplete holdout coverage
    cfg_path.write_text(json.dumps(cfg))
    _write_label_manifest(cfg_path.parent, aid)
    from src.labels.purged_folds import IncompatibleArtifactsError
    with mock.patch("src.labels.purged_folds.load_candles_for_range", return_value=_fake_candles()):
        with pytest.raises(IncompatibleArtifactsError):
            build_purged_fold("TEST", FOLD, OUTER_END, HOLDOUT_END, aid,
                               minimum_warmup_candles=10, interval_ms=INTERVAL_MS,
                               labels_root=tmp_path / "labels", candles_root=tmp_path / "c",
                               datasets_root=tmp_path / "datasets", run_id="x")


def test_corrupted_label_bundle_fails_hash_verification(tmp_path):
    aid = _make_label_artifact(tmp_path)
    label_dir = tmp_path / "labels" / "symbol=TEST" / f"artifact={aid}"
    # corrupt labels.parquet AFTER the manifest was written -> hash mismatch
    (label_dir / LABELS_FILENAME).write_bytes(b"corrupted")
    from src.labels.purged_folds import IncompatibleArtifactsError
    with mock.patch("src.labels.purged_folds.load_candles_for_range", return_value=_fake_candles()):
        with pytest.raises(IncompatibleArtifactsError):
            build_purged_fold("TEST", FOLD, OUTER_END, HOLDOUT_END, aid,
                               minimum_warmup_candles=10, interval_ms=INTERVAL_MS,
                               labels_root=tmp_path / "labels", candles_root=tmp_path / "c",
                               datasets_root=tmp_path / "datasets", run_id="x")


def test_corrupt_fold_bundle_quarantined_and_rebuilt(tmp_path):
    aid = _make_label_artifact(tmp_path)
    first = _build(tmp_path, aid)
    # corrupt the published fold bundle
    import pathlib
    idx_path = pathlib.Path(first.sample_index_path)
    idx_path.write_bytes(b"garbage")
    second = _build(tmp_path, aid)
    assert not second.reused_existing  # quarantined + rebuilt, not blindly reused
    assert pq.read_table(second.sample_index_path).num_rows == 250
    quarantines = list((tmp_path / "datasets" / "symbol=TEST").glob(".quarantine-*"))
    assert len(quarantines) == 1