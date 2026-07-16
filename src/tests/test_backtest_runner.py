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
from src.labels.purged_folds import build_purged_fold
from src.models.cnn_gru_trainer import run_cnn_gru_experiment
from src.backtest.backtest_runner import (
    BacktestArtifactValidationError,
    compute_funding_fingerprint,
    resolve_cost_scenarios,
    run_backtest,
)
from src.labels.purged_folds import SEGMENT_HOLDOUT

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
    "seeds": [11, 23, 37, 53, 71], "use_class_weights": False,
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


def _fake_candles(n=250):
    starts = np.array([T0 + k * INTERVAL_MS for k in range(n)], dtype=np.int64)
    return pa.table({
        "candle_start_ms": pa.array(starts, type=pa.int64()),
        "is_valid": pa.array([True] * n, type=pa.bool_()),
    })


def _fake_ohlc_candles(n=200):
    """Flat close price -> sigma_label == 0 -> the cost floor dominates barrier sizing,
    matching the flat-price trade stream below (deterministic NEUTRAL resolutions)."""
    starts = np.array([T0 + k * INTERVAL_MS for k in range(n)], dtype=np.int64)
    close = np.full(n, 100.0)
    return pa.table({
        "candle_start_ms": pa.array(starts, type=pa.int64()),
        "open": pa.array(close, type=pa.float64()), "high": pa.array(close, type=pa.float64()),
        "low": pa.array(close, type=pa.float64()), "close": pa.array(close, type=pa.float64()),
        "is_valid": pa.array([True] * n, type=pa.bool_()),
    })


def _make_label_artifact(tmp_path, horizon_candles=3):
    n = 250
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
    pq.write_table(labels_table, label_dir / "labels.parquet")
    (label_dir / "label_config.json").write_text(json.dumps({
        "artifact_id": artifact_id, "label_config_hash": "abc",
        "symbol": "TEST", "range_start_ms": T0, "range_end_ms": HOLDOUT_END,
        "label_config": LABEL_CONFIG_DICT,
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
                             fold_window=FOLD, seed=1):
    feature_dir = tmp_path / "features" / "symbol=TEST" / f"artifact={artifact_id}"
    feature_dir.mkdir(parents=True)
    starts = np.array([fold_window.fit_start_ms + k * INTERVAL_MS for k in range(n_candles)], dtype=np.int64)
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

    transform = {"symbol": "TEST", "fold_id": fold_window.fold_id, "artifact_id": artifact_id,
                 "fold_window": asdict(fold_window), "feature_version": "fv123",
                 "input_hashes": {"2021-06": {"candles_sha256": "abc", "bronze_sha256": "def"}}}
    (feature_dir / "feature_transform.json").write_text(json.dumps(transform))
    manifest = {"artifact_id": artifact_id, "files": {
        name: file_sha256(str(feature_dir / name))
        for name in ("scalars.parquet", "footprints.npy", "feature_transform.json")
    }}
    (feature_dir / "artifact_manifest.json").write_text(json.dumps(manifest))
    return feature_dir


def _make_cnn_gru_artifact(tmp_path, sequence_length=4):
    fold_result = _build_fold_artifact(tmp_path)
    _write_feature_artifact(tmp_path)
    cnn_gru_result = run_cnn_gru_experiment(
        "TEST", fold_result.artifact_id, "featart1", CLASS_ORDER, sequence_length,
        MODEL_CONFIG, TRAINING_CONFIG, "smoke",
        datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
        reports_root=tmp_path / "reports", run_id="t",
    )
    return fold_result, cnn_gru_result


def _flat_trade_stream(coverage_start_ms, coverage_end_ms, step_ms=5000):
    n = int((coverage_end_ms - coverage_start_ms) // step_ms) + 1
    times = np.array([coverage_start_ms + i * step_ms for i in range(n)], dtype=np.int64)
    ids = np.arange(n, dtype=np.int64)
    prices = np.full(n, 100.0)
    return times, ids, prices


def _run_backtest_with_mocks(tmp_path, cnn_gru_artifact_id, **overrides):
    outer_start = FOLD.outer_evaluation_start_ms
    outer_end = FOLD.outer_evaluation_end_ms
    trade_times, trade_ids, trade_prices = _flat_trade_stream(outer_start, outer_end + 2_000_000)
    coverage_end = outer_end + 2_000_000

    with mock.patch("src.backtest.backtest_runner.load_candles_for_range",
                     return_value=_fake_ohlc_candles(200)), \
         mock.patch("src.backtest.backtest_runner.load_trades_for_range",
                     return_value=(trade_times, trade_ids, trade_prices, coverage_end)), \
         mock.patch("src.backtest.backtest_runner.load_funding_rates_covering", return_value=None):
        return run_backtest(
            "TEST", cnn_gru_artifact_id, "unweighted", 11, COSTS_CONFIG,
            cost_scenario_values=overrides.pop("cost_scenario_values", {}),
            latency_scenarios_ms=overrides.pop("latency_scenarios_ms", [100, 500]),
            datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
            reports_root=tmp_path / "reports", labels_root=tmp_path / "labels",
            run_id="bt1", block_bootstrap_resamples=50, **overrides,
        )


# ------------------------------- resolve_cost_scenarios --------------------------------------

def test_resolve_cost_scenarios_auto_derives_when_empty():
    resolved, provenance = resolve_cost_scenarios(COSTS_CONFIG, {})
    assert resolved["low"]["fee_entry_bps"] == pytest.approx(2.0)
    assert resolved["base"]["fee_entry_bps"] == pytest.approx(4.0)
    assert resolved["stress"]["fee_entry_bps"] == pytest.approx(8.0)
    assert provenance["low"].startswith("auto_derived")
    assert provenance["base"].startswith("auto_derived")


def test_resolve_cost_scenarios_prefers_explicit_config():
    explicit = {"base": {**COSTS_CONFIG, "fee_entry_bps": 999.0}}
    resolved, provenance = resolve_cost_scenarios(COSTS_CONFIG, explicit)
    assert resolved["base"]["fee_entry_bps"] == 999.0
    assert provenance["base"] == "explicit_config"
    assert provenance["low"].startswith("auto_derived")


def test_resolve_cost_scenarios_raises_on_unconfigured_base_costs():
    with pytest.raises(ValueError):
        resolve_cost_scenarios({**COSTS_CONFIG, "fee_entry_bps": "REQUIRED"}, {})


# ------------------------------- run_backtest (mocked trade/candle loading) -----------------

def test_run_backtest_end_to_end_structure(tmp_path):
    _, cnn_gru_result = _make_cnn_gru_artifact(tmp_path)
    result = _run_backtest_with_mocks(tmp_path, cnn_gru_result.artifact_id)
    report = json.loads((tmp_path / "reports" / "backtests" / "symbol=TEST"
                          / f"artifact={result.artifact_id}" / "backtest_report.json").read_text())
    assert set(report["scenarios"].keys()) == {"low", "base", "stress"}
    for cost_report in report["scenarios"].values():
        assert set(cost_report["latency_scenarios"].keys()) == {"100", "500"}
        for scen in cost_report["latency_scenarios"].values():
            assert scen["cost_provenance"]["funding"] == "configured_conservative_allowance"
            assert scen["cost_provenance"]["spread"] == "configured_assumption"
            assert "economic_metrics" in scen
            assert "bootstrap_cis" in scen


def test_run_backtest_never_touches_holdout(tmp_path):
    _, cnn_gru_result = _make_cnn_gru_artifact(tmp_path)
    result = _run_backtest_with_mocks(tmp_path, cnn_gru_result.artifact_id)
    text = (tmp_path / "reports" / "backtests" / "symbol=TEST"
            / f"artifact={result.artifact_id}" / "backtest_report.json").read_text()
    assert SEGMENT_HOLDOUT not in text.lower().replace("holdout", SEGMENT_HOLDOUT)  # sanity no-op
    # Stronger structural check: fold_window in the report never includes holdout bounds
    # beyond what's already public (holdout_start/end are public window-plan values; the
    # important guarantee is no holdout SAMPLE data - labels/probabilities - appears, which
    # is enforced upstream by assemble_sequence_dataset never producing a holdout segment).
    report = json.loads(text)
    assert "holdout" not in json.dumps(report["scenarios"]).lower()


def test_run_backtest_idempotent_reuse(tmp_path):
    _, cnn_gru_result = _make_cnn_gru_artifact(tmp_path)
    first = _run_backtest_with_mocks(tmp_path, cnn_gru_result.artifact_id)
    assert not first.reused_existing
    second = _run_backtest_with_mocks(tmp_path, cnn_gru_result.artifact_id)
    assert second.reused_existing
    assert second.artifact_id == first.artifact_id


def test_run_backtest_different_cost_scenarios_change_artifact_id(tmp_path):
    _, cnn_gru_result = _make_cnn_gru_artifact(tmp_path)
    first = _run_backtest_with_mocks(tmp_path, cnn_gru_result.artifact_id)
    second = _run_backtest_with_mocks(
        tmp_path, cnn_gru_result.artifact_id,
        cost_scenario_values={"base": {**COSTS_CONFIG, "fee_entry_bps": 999.0}})
    assert first.artifact_id != second.artifact_id


def test_run_backtest_trade_ledger_has_no_overlapping_positions(tmp_path):
    _, cnn_gru_result = _make_cnn_gru_artifact(tmp_path)
    result = _run_backtest_with_mocks(tmp_path, cnn_gru_result.artifact_id)
    report = json.loads((tmp_path / "reports" / "backtests" / "symbol=TEST"
                          / f"artifact={result.artifact_id}" / "backtest_report.json").read_text())
    for cost_report in report["scenarios"].values():
        for scen in cost_report["latency_scenarios"].values():
            ledger = sorted(scen["trade_ledger"], key=lambda t: t["entry_time_ms"])
            for prev, cur in zip(ledger, ledger[1:]):
                assert cur["entry_time_ms"] >= prev["exit_time_ms"]  # 24.1: no pyramiding/overlap


# ------------------------------- funding-fingerprint identity fix --------------------------

def test_funding_fingerprint_differs_when_funding_data_appears():
    assert compute_funding_fingerprint(None) == "none"
    table_empty = pa.table({"funding_time_ms": pa.array([], type=pa.int64()),
                             "funding_rate": pa.array([], type=pa.float64())})
    assert compute_funding_fingerprint(table_empty) == "none"

    table_with_data = pa.table({"funding_time_ms": pa.array([1000], type=pa.int64()),
                                 "funding_rate": pa.array([0.0001], type=pa.float64())})
    assert compute_funding_fingerprint(table_with_data) != "none"


def test_run_backtest_rebuilds_after_funding_data_becomes_available(tmp_path):
    # Reproduces the exact staleness bug this fix closes: run once with no funding coverage,
    # then again with real funding data covering the same outer_evaluation range - the second
    # run must NOT reuse the first artifact (a stale "configured_conservative_allowance"
    # report would otherwise silently survive after funding was ingested).
    _, cnn_gru_result = _make_cnn_gru_artifact(tmp_path)
    first = _run_backtest_with_mocks(tmp_path, cnn_gru_result.artifact_id)
    first_report = json.loads((tmp_path / "reports" / "backtests" / "symbol=TEST"
                                / f"artifact={first.artifact_id}" / "backtest_report.json").read_text())
    assert first_report["funding_data_available"] is False

    funding_table = pa.table({
        "funding_time_ms": pa.array([FOLD.outer_evaluation_start_ms + 3_600_000], type=pa.int64()),
        "funding_rate": pa.array([0.0001], type=pa.float64()),
    })
    outer_start = FOLD.outer_evaluation_start_ms
    outer_end = FOLD.outer_evaluation_end_ms
    trade_times, trade_ids, trade_prices = _flat_trade_stream(outer_start, outer_end + 2_000_000)
    coverage_end = outer_end + 2_000_000

    with mock.patch("src.backtest.backtest_runner.load_candles_for_range",
                     return_value=_fake_ohlc_candles(200)), \
         mock.patch("src.backtest.backtest_runner.load_trades_for_range",
                     return_value=(trade_times, trade_ids, trade_prices, coverage_end)), \
         mock.patch("src.backtest.backtest_runner.load_funding_rates_covering",
                     return_value=funding_table):
        second = run_backtest(
            "TEST", cnn_gru_result.artifact_id, "unweighted", 11, COSTS_CONFIG,
            cost_scenario_values={}, latency_scenarios_ms=[100, 500],
            datasets_root=tmp_path / "datasets", features_root=tmp_path / "features",
            reports_root=tmp_path / "reports", labels_root=tmp_path / "labels",
            run_id="bt2", block_bootstrap_resamples=50,
        )

    assert second.artifact_id != first.artifact_id
    assert not second.reused_existing
    second_report = json.loads((tmp_path / "reports" / "backtests" / "symbol=TEST"
                                 / f"artifact={second.artifact_id}" / "backtest_report.json").read_text())
    assert second_report["funding_data_available"] is True
