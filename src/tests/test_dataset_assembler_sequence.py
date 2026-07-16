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
from src.models.dataset import (
    ASSEMBLED_SEGMENTS,
    IncompatibleAssemblyError,
    assemble_sequence_dataset,
)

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
CLASS_ORDER = ["DOWN", "NEUTRAL", "UP"]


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
    for name in SCALAR_FEATURE_NAMES:
        raw = rng.normal(size=n_candles)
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
    return feature_dir, starts, footprints


def _assemble_seq(tmp_path, sequence_length, warmup=10, **feature_kwargs):
    fold_result = _build_fold_artifact(tmp_path, warmup=warmup)
    _write_feature_artifact(tmp_path, **feature_kwargs)
    assembled = assemble_sequence_dataset(
        "TEST", fold_result.artifact_id, "featart1", CLASS_ORDER, sequence_length,
        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
    )
    return fold_result, assembled


def test_sequence_shapes_and_never_holdout(tmp_path):
    T = 8
    fold_result, assembled = _assemble_seq(tmp_path, T)
    assert set(assembled.segments.keys()) == {SEGMENT_FIT, SEGMENT_INNER, SEGMENT_OUTER}
    assert SEGMENT_HOLDOUT not in ASSEMBLED_SEGMENTS
    for seg in ASSEMBLED_SEGMENTS:
        s = assembled.segments[seg]
        if s.n > 0:
            assert s.footprint.shape == (s.n, T, 2, 65)
            assert s.scalar_scaled.shape == (s.n, T, 16)
            # Milestone 7: label/barrier fields must be populated and row-aligned.
            assert len(s.entry_reference_price) == s.n
            assert len(s.upper_price) == s.n
            assert len(s.lower_price) == s.n
            assert np.all(s.upper_price > s.entry_reference_price)
            assert np.all(s.lower_price < s.entry_reference_price)
        assert s.footprint.dtype == np.float32
        assert s.scalar_scaled.dtype == np.float32


def test_longer_sequence_excludes_more_early_samples(tmp_path):
    # warmup=10 -> fit segment's first 10 valid-run-length positions are excluded regardless
    # of T; a larger T additionally excludes samples near each segment's own start (since
    # valid_run_length resets to small values right after a segment boundary is meaningless
    # here - it's a running count over the WHOLE loaded candle range, so within-fold segments
    # don't reset it). Assert monotonic non-increase in row count as T grows.
    fold_result = _build_fold_artifact(tmp_path)
    _write_feature_artifact(tmp_path)
    small_t = assemble_sequence_dataset("TEST", fold_result.artifact_id, "featart1", CLASS_ORDER, 4,
                                         datasets_root=tmp_path / "datasets", features_root=tmp_path / "features")
    large_t = assemble_sequence_dataset("TEST", fold_result.artifact_id, "featart1", CLASS_ORDER, 32,
                                         datasets_root=tmp_path / "datasets", features_root=tmp_path / "features")
    for seg in ASSEMBLED_SEGMENTS:
        assert large_t.segments[seg].n <= small_t.segments[seg].n


def test_window_values_match_expected_grid_slice(tmp_path):
    T = 5
    fold_result, assembled = _assemble_seq(tmp_path, T)
    fit = assembled.segments[SEGMENT_FIT]
    assert fit.n > 0
    grid_start = FOLD.fit_start_ms
    end_idx0 = int((fit.candle_start_ms[0] - grid_start) // INTERVAL_MS)

    rng = np.random.default_rng(1)
    expected_scalars = {name: rng.normal(size=200) for name in SCALAR_FEATURE_NAMES}
    expected_footprints = rng.normal(size=(200, *FOOTPRINT_SHAPE)).astype(np.float64)

    first_name = SCALAR_FEATURE_NAMES[0]
    expected_window_scalar = expected_scalars[first_name][end_idx0 - T + 1:end_idx0 + 1]
    assert np.allclose(fit.scalar_scaled[0, :, 0], expected_window_scalar, atol=1e-5)
    expected_window_fp = expected_footprints[end_idx0 - T + 1:end_idx0 + 1]
    assert np.allclose(fit.footprint[0], expected_window_fp, atol=1e-5)
    # The last position in the window IS the decision candle itself.
    assert fit.candle_start_ms[0] == grid_start + end_idx0 * INTERVAL_MS


def test_sequence_length_zero_or_negative_rejected(tmp_path):
    fold_result = _build_fold_artifact(tmp_path)
    _write_feature_artifact(tmp_path)
    with pytest.raises(ValueError):
        assemble_sequence_dataset("TEST", fold_result.artifact_id, "featart1", CLASS_ORDER, 0,
                                   datasets_root=tmp_path / "datasets", features_root=tmp_path / "features")


def test_feature_artifact_invalid_candle_inside_window_raises_when_rejecting(tmp_path):
    fold_result = _build_fold_artifact(tmp_path)
    # Candle 45 sits inside the T=5 window ending at candle 48 (fit segment, warm-up complete)
    # but the feature artifact marks it invalid - the fold's valid_run_length (built from the
    # candle table, which says everything is valid) disagrees with the feature artifact, which
    # must fail closed rather than silently include a feature-invalid candle in a sequence.
    _write_feature_artifact(tmp_path, invalid_indices=(45,))
    with pytest.raises(IncompatibleAssemblyError):
        assemble_sequence_dataset("TEST", fold_result.artifact_id, "featart1", CLASS_ORDER, 5,
                                   datasets_root=tmp_path / "datasets", features_root=tmp_path / "features")
