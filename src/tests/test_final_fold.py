import json
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.common.hashing import file_sha256
from src.features.window_planner import FinalFoldWindow, InsufficientDataError, plan_final_fold_window
from src.labels.build import LABEL_CONFIG_FILENAME, LABELS_FILENAME
from src.labels.purged_folds import SEGMENT_FIT, SEGMENT_HOLDOUT, SEGMENT_INNER, SplitLeakageError
import src.final_test.final_fold as final_fold_module
from src.final_test.final_fold import (
    FINAL_FOLD_DEFINITION_FILENAME,
    build_final_fold,
    final_fold_artifact_dir,
)

INTERVAL_MS = 300_000
T0 = 1_622_505_600_000

# fit = candles 0-99, calibration_tail = 100-149, holdout = 150-199 - no outer stage at all.
FIT_START = T0
FIT_END = T0 + 100 * INTERVAL_MS
CAL_TAIL_END = T0 + 150 * INTERVAL_MS
HOLDOUT_END = T0 + 200 * INTERVAL_MS

FINAL_FOLD = FinalFoldWindow(fit_start_ms=FIT_START, fit_end_ms=FIT_END,
                              calibration_tail_start_ms=FIT_END, calibration_tail_end_ms=CAL_TAIL_END)


def _make_label_artifact(tmp_path, horizon_candles=3):
    n = 200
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
    (label_dir / "artifact_manifest.json").write_text(json.dumps({
        "artifact_id": artifact_id,
        "files": {name: file_sha256(str(label_dir / name))
                  for name in (LABELS_FILENAME, LABEL_CONFIG_FILENAME)},
    }))
    return artifact_id


def _fake_candles(n=200):
    starts = np.array([T0 + k * INTERVAL_MS for k in range(n)], dtype=np.int64)
    return pa.table({
        "candle_start_ms": pa.array(starts, type=pa.int64()),
        "is_valid": pa.array([True] * n, type=pa.bool_()),
    })


def _build(tmp_path, label_artifact_id, final_fold=FINAL_FOLD, holdout_end=HOLDOUT_END, warmup=10):
    with mock.patch("src.final_test.final_fold.load_candles_for_range", return_value=_fake_candles()):
        return build_final_fold(
            "TEST", final_fold, holdout_end, label_artifact_id,
            minimum_warmup_candles=warmup, interval_ms=INTERVAL_MS,
            labels_root=tmp_path / "labels", candles_root=tmp_path / "candles",
            datasets_root=tmp_path / "datasets", run_id="t",
        )


def _index(result, tmp_path):
    d = final_fold_artifact_dir(tmp_path / "datasets", "TEST", result["artifact_id"])
    return pq.read_table(d / "sample_index.parquet").to_pydict()


def test_segments_assigned_no_outer_stage(tmp_path):
    aid = _make_label_artifact(tmp_path)
    result = _build(tmp_path, aid)
    d = _index(result, tmp_path)
    seg = d["segment"]
    starts = d["decision_candle_start_ms"]
    by_candle = {(s - T0) // INTERVAL_MS: g for s, g in zip(starts, seg)}
    assert by_candle[50] == SEGMENT_FIT
    assert by_candle[120] == SEGMENT_INNER
    assert by_candle[170] == SEGMENT_HOLDOUT
    assert "outer_evaluation" not in set(seg)


def test_purge_by_actual_label_end(tmp_path):
    # horizon 3: fit samples whose label_end reaches calibration_tail_start (=FIT_END) purged.
    aid = _make_label_artifact(tmp_path, horizon_candles=3)
    result = _build(tmp_path, aid)
    d = _index(result, tmp_path)
    by_candle = {(s - T0) // INTERVAL_MS: (p, r, v) for s, p, r, v in zip(
        d["decision_candle_start_ms"], d["purged"], d["purge_reason"], d["sample_valid"])}
    assert by_candle[95] == (False, None, True)
    for k in (96, 97, 98):
        purged, reason, valid = by_candle[k]
        assert purged and reason == "label_end_reaches_inner_calibration" and not valid


def test_holdout_redaction(tmp_path):
    aid = _make_label_artifact(tmp_path)
    result = _build(tmp_path, aid)
    d = final_fold_artifact_dir(tmp_path / "datasets", "TEST", result["artifact_id"])
    definition = json.loads((d / FINAL_FOLD_DEFINITION_FILENAME).read_text())
    assert set(definition["holdout"].keys()) == {"total_rows", "sealed"}
    assert definition["holdout"]["sealed"] is True
    assert "holdout" not in definition["segment_counts"]
    assert set(definition["segment_counts"].keys()) == {SEGMENT_FIT, SEGMENT_INNER}


def test_idempotent_reuse(tmp_path):
    aid = _make_label_artifact(tmp_path)
    first = _build(tmp_path, aid)
    assert not first["reused_existing"]
    second = _build(tmp_path, aid)
    assert second["reused_existing"]
    assert second["artifact_id"] == first["artifact_id"]


def test_split_leakage_fatal_on_misconfigured_boundary(tmp_path):
    # Same technique as test_purged_folds.py's analogous test: independently break the PURGE
    # boundaries (shifted +5 candles) while segment MEMBERSHIP (_assign_final_segments) stays
    # correct - purge under-purges relative to the real later-segment start, and the
    # independent split-leakage check (which recomputes min decision_time from actual segment
    # membership, not from the buggy boundaries) must catch the resulting leak.
    aid = _make_label_artifact(tmp_path, horizon_candles=3)

    real_boundaries = final_fold_module._final_segment_boundaries

    def buggy_boundaries(final_fold):
        return {seg: b + 5 * INTERVAL_MS for seg, b in real_boundaries(final_fold).items()}

    with mock.patch("src.final_test.final_fold.load_candles_for_range", return_value=_fake_candles()):
        with mock.patch("src.final_test.final_fold._final_segment_boundaries",
                         side_effect=buggy_boundaries):
            with pytest.raises(SplitLeakageError):
                build_final_fold(
                    "TEST", FINAL_FOLD, HOLDOUT_END, aid,
                    minimum_warmup_candles=10, interval_ms=INTERVAL_MS,
                    labels_root=tmp_path / "labels", candles_root=tmp_path / "candles",
                    datasets_root=tmp_path / "datasets", run_id="t2",
                )


def test_plan_final_fold_window_reads_reference_fold(tmp_path):
    ref_fit_start_ms = 1_600_000_000_000
    ref_holdout_start_ms = 1_700_000_000_000  # ~3.2 years later - plenty of room for 2 "months"
    fold_definition = {
        "holdout_start_ms": ref_holdout_start_ms,
        "fold_window": {"fit_start_ms": ref_fit_start_ms},
    }

    class FakeSplits:
        inner_calibration_months = 1
        minimum_training_months = 1

    one_month_ms = 2_000_000_000  # arbitrary fixed unit for this mocked _add_months
    with mock.patch("src.features.window_planner._add_months",
                     side_effect=lambda ms, n: ms + n * one_month_ms):
        window = plan_final_fold_window(fold_definition, FakeSplits())
    assert window.fit_start_ms == ref_fit_start_ms
    assert window.calibration_tail_end_ms == ref_holdout_start_ms
    assert window.fit_end_ms == window.calibration_tail_start_ms
    assert window.calibration_tail_start_ms == ref_holdout_start_ms - one_month_ms


def test_plan_final_fold_window_insufficient_data_raises(tmp_path):
    fold_definition = {
        "holdout_start_ms": FIT_START + 5 * 24 * 3600 * 1000,  # only 5 days of pre-holdout data
        "fold_window": {"fit_start_ms": FIT_START},
    }

    class FakeSplits:
        inner_calibration_months = 1
        minimum_training_months = 6

    with pytest.raises(InsufficientDataError):
        plan_final_fold_window(fold_definition, FakeSplits())
