import json
from dataclasses import asdict
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.common.hashing import file_sha256
from src.features.scalars import SCALAR_FEATURE_NAMES
from src.features.window_planner import FoldWindow
from src.labels.purged_folds import SEGMENT_FIT, SEGMENT_HOLDOUT, SEGMENT_INNER, SEGMENT_OUTER, build_purged_fold
from src.models.dataset import ASSEMBLED_SEGMENTS, IncompatibleAssemblyError, assemble_single_candle_dataset

INTERVAL_MS = 300_000
T0 = 1_622_505_600_000
FIT_START = T0
FIT_END = T0 + 100 * INTERVAL_MS
INNER_END = T0 + 150 * INTERVAL_MS
OUTER_END = T0 + 200 * INTERVAL_MS
HOLDOUT_END = T0 + 250 * INTERVAL_MS

FOLD = FoldWindow(fold_id=1, fit_start_ms=FIT_START, fit_end_ms=FIT_END,
                   inner_calibration_start_ms=FIT_END, inner_calibration_end_ms=INNER_END,
                   outer_evaluation_start_ms=INNER_END, outer_evaluation_end_ms=OUTER_END)

FOOTPRINT_SHAPE = (2, 65)


def _fake_candles(n=250):
    starts = np.array([T0 + k * INTERVAL_MS for k in range(n)], dtype=np.int64)
    return pa.table({
        "candle_start_ms": pa.array(starts, type=pa.int64()),
        "is_valid": pa.array([True] * n, type=pa.bool_()),
    })


def _make_label_artifact(tmp_path, horizon_candles=3):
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
        "return_at_time_barrier_bps": pa.array([0.0] * n, type=pa.float64()),
    })
    artifact_id = "testlabelart"
    label_dir = tmp_path / "labels" / "symbol=TEST" / f"artifact={artifact_id}"
    label_dir.mkdir(parents=True)
    pq.write_table(labels_table, label_dir / "labels.parquet")
    (label_dir / "label_config.json").write_text(json.dumps({
        "artifact_id": artifact_id, "label_config_hash": "abc",
        "symbol": "TEST", "range_start_ms": T0, "range_end_ms": HOLDOUT_END,
        "label_config": {"interval_ms": INTERVAL_MS},
        "decision_candle_count": n, "valid_label_count": n,
        "same_ms_opposite_barrier_count": 0,
    }))
    (label_dir / "artifact_manifest.json").write_text(json.dumps({
        "artifact_id": artifact_id,
        "files": {name: file_sha256(str(label_dir / name))
                  for name in ("labels.parquet", "label_config.json")},
    }))
    return artifact_id


def _build_fold_artifact(tmp_path, warmup=10):
    label_id = _make_label_artifact(tmp_path)
    with mock.patch("src.labels.purged_folds.load_candles_for_range", return_value=_fake_candles()):
        return build_purged_fold(
            "TEST", FOLD, OUTER_END, HOLDOUT_END, label_id,
            minimum_warmup_candles=warmup, interval_ms=INTERVAL_MS,
            labels_root=tmp_path / "labels", candles_root=tmp_path / "candles",
            datasets_root=tmp_path / "datasets", run_id="t",
        )


def _write_feature_artifact(tmp_path, artifact_id="featart1", n_candles=200,
                             fold_window=FOLD, invalid_indices=(), seed=1):
    feature_dir = tmp_path / "features" / "symbol=TEST" / f"artifact={artifact_id}"
    feature_dir.mkdir(parents=True)
    starts = np.array([fold_window.fit_start_ms + k * INTERVAL_MS for k in range(n_candles)], dtype=np.int64)
    is_valid = np.array([True] * n_candles)
    for i in invalid_indices:
        is_valid[i] = False
    columns = {
        "candle_start_ms": pa.array(starts, type=pa.int64()),
        "is_valid": pa.array(is_valid, type=pa.bool_()),
        "warmup_complete": pa.array([True] * n_candles, type=pa.bool_()),
        "zero_range_flag": pa.array([False] * n_candles, type=pa.bool_()),
    }
    rng = np.random.default_rng(seed)
    raws = {}
    for name in SCALAR_FEATURE_NAMES:
        raw = rng.normal(size=n_candles)
        raws[name] = raw
        columns[name] = pa.array(raw, type=pa.float64())
        columns[f"{name}_scaled"] = pa.array(raw, type=pa.float64())
    scalars = pa.table(columns)
    pq.write_table(scalars, feature_dir / "scalars.parquet")

    footprints = rng.normal(size=(n_candles, *FOOTPRINT_SHAPE)).astype(np.float64)
    np.save(feature_dir / "footprints.npy", footprints)

    transform = {"symbol": "TEST", "fold_id": fold_window.fold_id, "artifact_id": artifact_id,
                 "fold_window": asdict(fold_window)}
    (feature_dir / "feature_transform.json").write_text(json.dumps(transform))
    manifest = {"artifact_id": artifact_id, "files": {
        name: file_sha256(str(feature_dir / name))
        for name in ("scalars.parquet", "footprints.npy", "feature_transform.json")
    }}
    (feature_dir / "artifact_manifest.json").write_text(json.dumps(manifest))
    return feature_dir, starts, footprints, raws


CLASS_ORDER = ["DOWN", "NEUTRAL", "UP"]


def _assemble(tmp_path, warmup=10, **feature_kwargs):
    fold_result = _build_fold_artifact(tmp_path, warmup=warmup)
    _write_feature_artifact(tmp_path, **feature_kwargs)
    assembled = assemble_single_candle_dataset(
        "TEST", fold_result.artifact_id, "featart1", CLASS_ORDER,
        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
    )
    return fold_result, assembled


def test_assembles_fit_inner_outer_and_never_holdout(tmp_path):
    fold_result, assembled = _assemble(tmp_path)
    assert set(assembled.segments.keys()) == {SEGMENT_FIT, SEGMENT_INNER, SEGMENT_OUTER}
    assert SEGMENT_HOLDOUT not in assembled.segments
    for seg in ASSEMBLED_SEGMENTS:
        assert assembled.segments[seg].n == fold_result.segment_counts[seg]


def test_row_values_align_with_correct_feature_grid_index(tmp_path):
    fold_result, assembled = _assemble(tmp_path)
    # Recompute expected via the same grid arithmetic dataset.py uses.
    fit = assembled.segments[SEGMENT_FIT]
    grid_start = FOLD.fit_start_ms
    idx0 = int((fit.candle_start_ms[0] - grid_start) // INTERVAL_MS)
    rng = np.random.default_rng(1)
    expected_scalars = {name: rng.normal(size=200) for name in SCALAR_FEATURE_NAMES}
    expected_footprints = rng.normal(size=(200, *FOOTPRINT_SHAPE)).astype(np.float64)
    first_name = SCALAR_FEATURE_NAMES[0]
    assert np.isclose(fit.scalar_scaled[0, 0], expected_scalars[first_name][idx0])
    assert np.allclose(fit.footprint[0], expected_footprints[idx0])


def test_holdout_never_reachable_even_if_requested(tmp_path):
    fold_result, assembled = _assemble(tmp_path)
    # No parameter of assemble_single_candle_dataset can produce a holdout segment - the
    # segment loop only ever iterates ASSEMBLED_SEGMENTS (FR-E, by construction).
    assert SEGMENT_HOLDOUT not in ASSEMBLED_SEGMENTS


def test_mismatched_fold_window_raises(tmp_path):
    fold_result = _build_fold_artifact(tmp_path)
    other_fold = FoldWindow(fold_id=1, fit_start_ms=FIT_START, fit_end_ms=FIT_END + INTERVAL_MS,
                             inner_calibration_start_ms=FIT_END, inner_calibration_end_ms=INNER_END,
                             outer_evaluation_start_ms=INNER_END, outer_evaluation_end_ms=OUTER_END)
    _write_feature_artifact(tmp_path, fold_window=other_fold)
    with pytest.raises(IncompatibleAssemblyError):
        assemble_single_candle_dataset("TEST", fold_result.artifact_id, "featart1", CLASS_ORDER,
                                        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features")


def test_mismatched_symbol_raises(tmp_path):
    fold_result = _build_fold_artifact(tmp_path)
    feature_dir, *_ = _write_feature_artifact(tmp_path)
    transform_path = feature_dir / "feature_transform.json"
    transform = json.loads(transform_path.read_text())
    transform["symbol"] = "OTHER"
    transform_path.write_text(json.dumps(transform))
    (feature_dir / "artifact_manifest.json").write_text(json.dumps({
        "artifact_id": "featart1",
        "files": {name: file_sha256(str(feature_dir / name))
                  for name in ("scalars.parquet", "footprints.npy", "feature_transform.json")},
    }))
    with pytest.raises(IncompatibleAssemblyError):
        assemble_single_candle_dataset("TEST", fold_result.artifact_id, "featart1", CLASS_ORDER,
                                        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features")


def test_corrupted_feature_bundle_fails_hash_verification(tmp_path):
    fold_result = _build_fold_artifact(tmp_path)
    feature_dir, *_ = _write_feature_artifact(tmp_path)
    (feature_dir / "scalars.parquet").write_bytes(b"corrupted")
    with pytest.raises(IncompatibleAssemblyError):
        assemble_single_candle_dataset("TEST", fold_result.artifact_id, "featart1", CLASS_ORDER,
                                        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features")


def test_out_of_grid_sample_raises(tmp_path):
    fold_result = _build_fold_artifact(tmp_path)
    # Feature grid only covers 120 candles (0-119) - outer segment (150-199) falls outside it.
    _write_feature_artifact(tmp_path, n_candles=120)
    with pytest.raises(IncompatibleAssemblyError):
        assemble_single_candle_dataset("TEST", fold_result.artifact_id, "featart1", CLASS_ORDER,
                                        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features")


def test_feature_artifact_marking_a_sample_valid_candle_invalid_raises(tmp_path):
    fold_result = _build_fold_artifact(tmp_path)
    # candle index 50 is within the fit segment and warm-up complete (warmup=10) in the fold
    # artifact, but the feature artifact claims it is invalid - artifacts disagree, must fail.
    _write_feature_artifact(tmp_path, invalid_indices=(50,))
    with pytest.raises(IncompatibleAssemblyError):
        assemble_single_candle_dataset("TEST", fold_result.artifact_id, "featart1", CLASS_ORDER,
                                        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features")
