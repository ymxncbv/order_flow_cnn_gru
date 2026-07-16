import json
from dataclasses import asdict
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.common.hashing import file_sha256
from src.features.scalars import SCALAR_FEATURE_NAMES
from src.features.window_planner import FinalFoldWindow
from src.labels.build import LABEL_CONFIG_FILENAME, LABELS_FILENAME
from src.final_test.final_fold import build_final_fold
from src.final_test.holdout_dataset import assemble_holdout_sequence_dataset
from src.models.dataset import assemble_sequence_dataset

INTERVAL_MS = 300_000
T0 = 1_622_505_600_000

FIT_START = T0
FIT_END = T0 + 100 * INTERVAL_MS
CAL_TAIL_END = T0 + 150 * INTERVAL_MS
HOLDOUT_END = T0 + 200 * INTERVAL_MS

FINAL_FOLD = FinalFoldWindow(fit_start_ms=FIT_START, fit_end_ms=FIT_END,
                              calibration_tail_start_ms=FIT_END, calibration_tail_end_ms=CAL_TAIL_END)
CLASS_ORDER = ["DOWN", "NEUTRAL", "UP"]
FOOTPRINT_SHAPE = (2, 65)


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


def _build_final_fold(tmp_path, label_artifact_id, warmup=10):
    with mock.patch("src.final_test.final_fold.load_candles_for_range", return_value=_fake_candles()):
        return build_final_fold(
            "TEST", FINAL_FOLD, HOLDOUT_END, label_artifact_id,
            minimum_warmup_candles=warmup, interval_ms=INTERVAL_MS,
            labels_root=tmp_path / "labels", candles_root=tmp_path / "candles",
            datasets_root=tmp_path / "datasets", run_id="t",
        )


def _write_feature_artifact(tmp_path, artifact_id="featart1", n_candles=200, seed=1):
    feature_dir = tmp_path / "features" / "symbol=TEST" / f"artifact={artifact_id}"
    feature_dir.mkdir(parents=True)
    starts = np.array([FIT_START + k * INTERVAL_MS for k in range(n_candles)], dtype=np.int64)
    columns = {
        "candle_start_ms": pa.array(starts, type=pa.int64()),
        "is_valid": pa.array([True] * n_candles, type=pa.bool_()),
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

    transform = {"symbol": "TEST", "artifact_id": artifact_id, "fold_window": asdict(FINAL_FOLD),
                 "feature_version": "fv123",
                 "input_hashes": {"2021-06": {"candles_sha256": "abc", "bronze_sha256": "def"}}}
    (feature_dir / "feature_transform.json").write_text(json.dumps(transform))
    manifest = {"artifact_id": artifact_id, "files": {
        name: file_sha256(str(feature_dir / name))
        for name in ("scalars.parquet", "footprints.npy", "feature_transform.json")
    }}
    (feature_dir / "artifact_manifest.json").write_text(json.dumps(manifest))
    return feature_dir


def test_assemble_holdout_sequence_dataset_returns_real_holdout_rows(tmp_path):
    label_id = _make_label_artifact(tmp_path)
    final_fold = _build_final_fold(tmp_path, label_id)
    _write_feature_artifact(tmp_path)

    holdout = assemble_holdout_sequence_dataset(
        "TEST", final_fold["artifact_id"], "featart1", CLASS_ORDER, sequence_length=4,
        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
    )
    assert holdout.segment == "holdout"
    assert holdout.n > 0
    # holdout candles are decision (candle END) times >= holdout_start_ms=CAL_TAIL_END; candle
    # 149's END lands exactly on that boundary and belongs to holdout (same "boundary candle
    # belongs to the next segment" convention as every other fold builder in this project).
    holdout_indices = (holdout.candle_start_ms - T0) // INTERVAL_MS
    assert np.all(holdout_indices >= 149)
    assert holdout.footprint.shape == (holdout.n, 4, *FOOTPRINT_SHAPE)
    assert holdout.scalar_scaled.shape == (holdout.n, 4, len(SCALAR_FEATURE_NAMES))
    assert np.all(np.isfinite(holdout.footprint))
    assert np.all(np.isfinite(holdout.scalar_scaled))


def test_ordinary_assemble_sequence_dataset_cannot_even_load_a_final_fold_artifact(tmp_path):
    # Regression/defense-in-depth guard, stronger than "returns empty holdout": the ordinary
    # (non-final-test) assembler hardcodes FOLD_DEFINITION_FILENAME ("fold_definition.json"),
    # which a final-fold artifact never publishes (only FINAL_FOLD_DEFINITION_FILENAME) - so it
    # cannot even be pointed at a final-fold artifact by mistake; it fails loudly instead of
    # silently producing a plausible-but-wrong dataset.
    label_id = _make_label_artifact(tmp_path)
    final_fold = _build_final_fold(tmp_path, label_id)
    _write_feature_artifact(tmp_path)

    with pytest.raises(FileNotFoundError):
        assemble_sequence_dataset(
            "TEST", final_fold["artifact_id"], "featart1", CLASS_ORDER, sequence_length=4,
            datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
        )
