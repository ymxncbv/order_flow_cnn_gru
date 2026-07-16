"""Full, real-shaped integration test for Milestone 8's freeze -> final-test-runner ->
acceptance-checklist chain, mirroring test_backtest_runner.py's approach: a real small
frozen_candidate checkpoint is trained via run_cnn_gru_experiment, then frozen and evaluated
against a synthetic-but-real HOLDOUT segment.
"""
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
from src.final_test.acceptance_checklist import evaluate_acceptance_checklist
from src.final_test.final_fold import FINAL_FOLD_DEFINITION_FILENAME, build_final_fold
from src.final_test.final_test_runner import HoldoutResultExposedError, run_final_test
from src.final_test.freeze import (
    FreezeValidationError,
    build_study_generation_record,
    freeze_study_generation,
    load_study_generation,
)
from src.models.cnn_gru_trainer import run_cnn_gru_experiment

INTERVAL_MS = 300_000
T0 = 1_622_505_600_000
FIT_START = T0
FIT_END = T0 + 100 * INTERVAL_MS
CAL_TAIL_END = T0 + 150 * INTERVAL_MS
HOLDOUT_END = T0 + 200 * INTERVAL_MS

FINAL_FOLD = FinalFoldWindow(fit_start_ms=FIT_START, fit_end_ms=FIT_END,
                              calibration_tail_start_ms=FIT_END, calibration_tail_end_ms=CAL_TAIL_END)

FOOTPRINT_SHAPE = (2, 65)
CLASS_ORDER = ["DOWN", "NEUTRAL", "UP"]

MODEL_CONFIG = {
    "profile_channels": 2,
    "cnn": {
        "conv1_out": 4, "conv1_kernel": 5, "conv1_stride": 1,
        "conv2_out": 8, "conv2_kernel": 3, "conv2_stride": 2,
        "conv3_out": 8, "conv3_kernel": 3, "conv3_stride": 2,
        "adaptive_pool_width": 4, "embedding_size": 8,
        "activation": "GELU", "normalization": "GroupNorm",
    },
    "scalar_encoder": {"output_size": 8},
    "gru": {"hidden_size": 8, "layers": 1, "bidirectional": False},
    "latest_token_skip_connection": True,
    "head": {"hidden_size": 8, "dropout": 0.1, "output_classes": 3},
}
TRAINING_CONFIG = {
    "learning_rate": 0.01, "weight_decay": 0.0001, "maximum_epochs": 2,
    "early_stopping_patience": 2, "lr_reduce_factor": 0.5, "lr_reduce_patience": 1,
    "gradient_clip_norm": 1.0, "effective_batch_size": 32,
    "seeds": [11], "use_class_weights": False,
}
LABEL_CONFIG_DICT = {
    "horizon_candles": 3, "barrier_multiplier": 1.0, "edge_buffer_bps": 2.0,
    "entry_latency_ms": 500, "candle_close_grace_ms": 1000, "maximum_entry_delay_ms": 10_000,
    "round_trip_cost_bps": 12.0, "label_volatility_half_life": 64.0, "interval_ms": INTERVAL_MS,
}
COSTS_CONFIG = {
    "fee_entry_bps": 4.0, "fee_exit_bps": 4.0,
    "half_spread_entry_bps": 0.5, "half_spread_exit_bps": 0.5,
    "market_impact_entry_bps": 1.0, "market_impact_exit_bps": 1.0,
    "funding_allowance_bps": 1.0,
}


def _make_label_artifact(tmp_path, horizon_candles=3):
    n = 200
    starts = np.array([T0 + k * INTERVAL_MS for k in range(n)], dtype=np.int64)
    ends = starts + INTERVAL_MS
    entry = ends + 1500
    label_end = entry + horizon_candles * INTERVAL_MS
    rng = np.random.default_rng(0)
    labels_table = pa.table({
        "decision_candle_start_ms": pa.array(starts, type=pa.int64()),
        "decision_time_ms": pa.array(ends, type=pa.int64()),
        "label": pa.array(rng.integers(0, 3, size=n).astype(np.int8), type=pa.int8()),
        "label_valid": pa.array([True] * n, type=pa.bool_()),
        "invalid_reason": pa.array([None] * n, type=pa.string()),
        "entry_reference_price": pa.array([100.0] * n, type=pa.float64()),
        "entry_reference_time_ms": pa.array(entry, type=pa.int64()),
        "entry_reference_agg_trade_id": pa.array(range(n), type=pa.int64()),
        "barrier_bps": pa.array([14.0] * n, type=pa.float64()),
        "upper_price": pa.array([100.0 * np.exp(0.0014)] * n, type=pa.float64()),
        "lower_price": pa.array([100.0 * np.exp(-0.0014)] * n, type=pa.float64()),
        "time_barrier_ms": pa.array(label_end, type=pa.int64()),
        "first_hit_time_ms": pa.array([-1] * n, type=pa.int64()),
        "first_hit_agg_trade_id": pa.array([-1] * n, type=pa.int64()),
        "time_to_hit_ms": pa.array([-1] * n, type=pa.int64()),
        "label_end_time_ms": pa.array(label_end, type=pa.int64()),
        "max_favorable_excursion_bps": pa.array([0.0] * n, type=pa.float64()),
        "max_adverse_excursion_bps": pa.array([0.0] * n, type=pa.float64()),
        "return_at_time_barrier_bps": pa.array([0.0] * n, type=pa.float64()),
    })
    artifact_id = "testlabelart"
    label_dir = tmp_path / "labels" / "symbol=TEST" / f"artifact={artifact_id}"
    label_dir.mkdir(parents=True)
    pq.write_table(labels_table, label_dir / LABELS_FILENAME)
    (label_dir / LABEL_CONFIG_FILENAME).write_text(json.dumps({
        "artifact_id": artifact_id, "label_config_hash": "abc",
        "symbol": "TEST", "range_start_ms": T0, "range_end_ms": HOLDOUT_END,
        "label_config": LABEL_CONFIG_DICT,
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


def _fake_ohlc_candles(n=200):
    starts = np.array([T0 + k * INTERVAL_MS for k in range(n)], dtype=np.int64)
    close = np.full(n, 100.0)
    return pa.table({
        "candle_start_ms": pa.array(starts, type=pa.int64()),
        "open": pa.array(close, type=pa.float64()), "high": pa.array(close, type=pa.float64()),
        "low": pa.array(close, type=pa.float64()), "close": pa.array(close, type=pa.float64()),
        "is_valid": pa.array([True] * n, type=pa.bool_()),
    })


def _flat_trade_stream(coverage_start_ms, coverage_end_ms, step_ms=5000):
    n = int((coverage_end_ms - coverage_start_ms) // step_ms) + 1
    times = np.array([coverage_start_ms + i * step_ms for i in range(n)], dtype=np.int64)
    ids = np.arange(n, dtype=np.int64)
    prices = np.full(n, 100.0)
    return times, ids, prices


def _build_final_fold_artifact(tmp_path, label_id, warmup=10):
    with mock.patch("src.final_test.final_fold.load_candles_for_range", return_value=_fake_candles()):
        return build_final_fold(
            "TEST", FINAL_FOLD, HOLDOUT_END, label_id,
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


def _build_frozen_candidate(tmp_path, sequence_length=4):
    label_id = _make_label_artifact(tmp_path)
    final_fold = _build_final_fold_artifact(tmp_path, label_id)
    _write_feature_artifact(tmp_path)
    cnn_gru_result = run_cnn_gru_experiment(
        "TEST", final_fold["artifact_id"], "featart1", CLASS_ORDER, sequence_length,
        MODEL_CONFIG, TRAINING_CONFIG, "frozen_candidate",
        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
        reports_root=tmp_path / "reports", run_id="t",
        fold_definition_filename=FINAL_FOLD_DEFINITION_FILENAME,
    )
    return final_fold, cnn_gru_result


def _freeze(tmp_path, final_fold, cnn_gru_result, *, cost_scenario="base", latency_scenario_ms=250,
            variant="unweighted", seed=11):
    record = build_study_generation_record(
        "TEST", final_fold["artifact_id"], "featart1", cnn_gru_result.artifact_id, variant, seed,
        COSTS_CONFIG, {}, cost_scenario, latency_scenario_ms, None,
        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
        funding_root=tmp_path / "funding", reports_root=tmp_path / "reports",
    )
    return freeze_study_generation(record, reports_root=tmp_path / "reports", run_id="freeze1")


def _run_final_test_with_mocks(tmp_path, study_generation_id, **overrides):
    trade_times, trade_ids, trade_prices = _flat_trade_stream(FIT_START, HOLDOUT_END + 2_000_000)
    coverage_end = HOLDOUT_END + 2_000_000

    with mock.patch("src.final_test.final_test_runner.load_candles_for_range",
                     return_value=_fake_ohlc_candles(200)), \
         mock.patch("src.final_test.final_test_runner.load_trades_for_range",
                     return_value=(trade_times, trade_ids, trade_prices, coverage_end)), \
         mock.patch("src.final_test.final_test_runner.load_funding_rates_covering", return_value=None):
        return run_final_test(
            "TEST", study_generation_id,
            datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
            reports_root=tmp_path / "reports", labels_root=tmp_path / "labels",
            run_id="ft1", block_bootstrap_resamples=50, **overrides,
        )


def test_freeze_and_run_final_test_end_to_end(tmp_path):
    final_fold, cnn_gru_result = _build_frozen_candidate(tmp_path)
    record = _freeze(tmp_path, final_fold, cnn_gru_result)
    study_generation_id = record["study_generation_id"]

    report = _run_final_test_with_mocks(tmp_path, study_generation_id)

    assert report["study_generation_id"] == study_generation_id
    for key in ("request_hash", "prediction_file_hash", "trade_ledger_hash", "report_hash"):
        assert report[key]
    ledger = sorted(report["trade_ledger"], key=lambda t: t["entry_time_ms"])
    for prev, cur in zip(ledger, ledger[1:]):
        assert cur["entry_time_ms"] >= prev["exit_time_ms"]  # 24.1: no overlap
    assert report["economic_metrics"]["market_exposure"] <= 1.0
    for k in ("fees", "spread", "market_impact", "latency", "funding"):
        assert k in report["cost_provenance"]


def test_freeze_rejects_mismatched_artifact_chain(tmp_path):
    final_fold, cnn_gru_result = _build_frozen_candidate(tmp_path)
    with pytest.raises(FreezeValidationError):
        build_study_generation_record(
            "TEST", final_fold["artifact_id"], "featart1", cnn_gru_result.artifact_id,
            "unweighted", 11, COSTS_CONFIG, {}, "not_a_real_scenario", 250, None,
            datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
            funding_root=tmp_path / "funding", reports_root=tmp_path / "reports",
        )


def test_freeze_is_idempotent(tmp_path):
    final_fold, cnn_gru_result = _build_frozen_candidate(tmp_path)
    first = _freeze(tmp_path, final_fold, cnn_gru_result)
    second = _freeze(tmp_path, final_fold, cnn_gru_result)
    assert first["study_generation_id"] == second["study_generation_id"]
    reloaded = load_study_generation("TEST", first["study_generation_id"], reports_root=tmp_path / "reports")
    assert reloaded["study_generation_id"] == first["study_generation_id"]


def test_run_final_test_never_refits_temperature_or_policy(tmp_path):
    final_fold, cnn_gru_result = _build_frozen_candidate(tmp_path)
    record = _freeze(tmp_path, final_fold, cnn_gru_result)

    def _boom(*args, **kwargs):
        raise AssertionError("fit_temperature/fit_ev_policy must never be called during run_final_test")

    with mock.patch("src.models.calibration.fit_temperature", side_effect=_boom), \
         mock.patch("src.backtest.policy.fit_ev_policy", side_effect=_boom):
        report = _run_final_test_with_mocks(tmp_path, record["study_generation_id"])
    assert report["frozen_decisions"]["temperature"] == record["frozen_decisions"]["temperature"]
    assert report["frozen_decisions"]["minimum_ev_bps"] == record["frozen_decisions"]["minimum_ev_bps"]


def test_reopened_attempt_produces_a_new_preserved_artifact_not_a_stale_reuse(tmp_path):
    # Regression for a self-caught bug: final_test_report.json is NOT content-addressed (it
    # carries a wall-clock timestamp and can legitimately differ run to run, e.g. more raw-trade
    # coverage becoming available between attempts) - publish_atomically's generic "identical
    # content, discard the republish" behavior would otherwise silently keep the FIRST attempt's
    # stale report even after a fully-recomputed, legitimately different second attempt.
    final_fold, cnn_gru_result = _build_frozen_candidate(tmp_path)
    record = _freeze(tmp_path, final_fold, cnn_gru_result)
    sgid = record["study_generation_id"]

    first = _run_final_test_with_mocks(tmp_path, sgid, attempt=1)
    second = _run_final_test_with_mocks(tmp_path, sgid, attempt=2)

    assert first["attempt"] == 1
    assert second["attempt"] == 2
    assert first["execution_timestamp_utc"] != second["execution_timestamp_utc"]
    # Both attempts remain permanently on disk (full audit trail), not just the latest.
    from src.final_test.final_test_runner import list_final_test_reports
    reports = list_final_test_reports(reports_root=tmp_path / "reports")
    attempts = sorted(r["attempt"] for r in reports if r["study_generation_id"] == sgid)
    assert attempts == [1, 2]


def test_acceptance_checklist_runs_without_crashing(tmp_path):
    final_fold, cnn_gru_result = _build_frozen_candidate(tmp_path)
    record = _freeze(tmp_path, final_fold, cnn_gru_result)
    report = _run_final_test_with_mocks(tmp_path, record["study_generation_id"])

    checklist = evaluate_acceptance_checklist(
        "TEST", record, final_test_report=report,
        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
        reports_root=tmp_path / "reports",
    )
    statuses = {item["status"] for item in checklist}
    assert statuses <= {"pass", "fail", "warn", "not_yet_applicable"}
    by_id = {item["criterion"]: item for item in checklist}
    assert by_id["36.10"]["status"] == "not_yet_applicable"
    assert by_id["36.9"]["status"] == "pass"
    assert by_id["36.8"]["status"] == "pass"


# --------------- governance fix: pre- vs post-holdout-access failure classification ----------
# Regression for the external review's blocking finding: a rerun must be permitted ONLY when the
# prior attempt failed strictly before HOLDOUT was ever touched. run_final_test itself draws
# that exact line via HoldoutResultExposedError - these tests prove the line is drawn correctly,
# independent of the webapp DB/task layer that consumes it.

def test_failure_after_holdout_access_is_wrapped_as_not_retriable(tmp_path):
    final_fold, cnn_gru_result = _build_frozen_candidate(tmp_path)
    record = _freeze(tmp_path, final_fold, cnn_gru_result)
    sgid = record["study_generation_id"]

    trade_times, trade_ids, trade_prices = _flat_trade_stream(FIT_START, HOLDOUT_END + 2_000_000)
    coverage_end = HOLDOUT_END + 2_000_000

    with mock.patch("src.final_test.final_test_runner.load_candles_for_range",
                     return_value=_fake_ohlc_candles(200)), \
         mock.patch("src.final_test.final_test_runner.load_trades_for_range",
                     return_value=(trade_times, trade_ids, trade_prices, coverage_end)), \
         mock.patch("src.final_test.final_test_runner.load_funding_rates_covering", return_value=None), \
         mock.patch("src.final_test.final_test_runner.simulate_trades",
                     side_effect=RuntimeError("simulated crash mid-execution, after scoring holdout")):
        with pytest.raises(HoldoutResultExposedError):
            run_final_test(
                "TEST", sgid, attempt=1,
                datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
                reports_root=tmp_path / "reports", labels_root=tmp_path / "labels",
                run_id="ft_fail1", block_bootstrap_resamples=50,
            )
    # And nothing was ever published for this attempt - a retry recomputes cleanly from scratch.
    from src.final_test.final_test_runner import final_test_artifact_dir
    assert not final_test_artifact_dir(tmp_path / "reports", "TEST", sgid, 1).exists()


def test_failure_before_holdout_access_is_not_wrapped(tmp_path):
    final_fold, cnn_gru_result = _build_frozen_candidate(tmp_path)
    record = _freeze(tmp_path, final_fold, cnn_gru_result)
    sgid = record["study_generation_id"]

    with mock.patch("src.final_test.final_test_runner.load_study_generation",
                     side_effect=FreezeValidationError("simulated disk read hiccup loading the frozen record")):
        with pytest.raises(FreezeValidationError):
            run_final_test(
                "TEST", sgid, attempt=1,
                datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
                reports_root=tmp_path / "reports", labels_root=tmp_path / "labels",
                run_id="ft_fail2", block_bootstrap_resamples=50,
            )


def test_validation_failure_after_staging_is_still_wrapped_as_not_retriable(tmp_path):
    # Even a failure AFTER the full report (with real economic content) was written to a
    # staging directory - but before publish_atomically - must be treated as usable-result
    # exposed, never as a safe operational failure.
    final_fold, cnn_gru_result = _build_frozen_candidate(tmp_path)
    record = _freeze(tmp_path, final_fold, cnn_gru_result)
    sgid = record["study_generation_id"]

    with mock.patch("src.final_test.final_test_runner._validate_final_test_staging",
                     side_effect=RuntimeError("simulated validation crash after staging was written")):
        with pytest.raises(HoldoutResultExposedError):
            _run_final_test_with_mocks(tmp_path, sgid, attempt=1)
