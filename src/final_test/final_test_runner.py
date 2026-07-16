"""Milestone 8's Final-Test Runner (systemplan.txt Phase 8; FR-E: single-use, HOLDOUT-only).

Reads a frozen study_generation.json record and executes the frozen model/temperature/EV-
policy/cost-scenario over the sealed HOLDOUT segment - the only place in this codebase that
assembles HOLDOUT data (via src.final_test.holdout_dataset) and the only place a study
generation's frozen decisions are ever spent for real. Nothing here is fit or refit: temperature
comes from the frozen record (never fit_temperature), the EV policy thresholds come from the
frozen record (never fit_ev_policy) - both would be a silent re-tuning against the very data
this workflow exists to protect.

Single-use governance is enforced by the API/task layer (webapp.backend.app.main /
webapp.backend.app.tasks / models.StudyGeneration), not here - this module is a pure function of
(study_generation_id -> report), safe to call from tests without any orchestration database
involved. It DOES, however, draw the one line the governance layer depends on: HoldoutResultExposedError
marks the exact point past which a failure can never be classified as a safe, retriable
operational failure (see that class's docstring) - a rerun is only ever permitted when the PRIOR
attempt failed strictly before that point, produced no usable result, and the request/config/
artifact chain is unchanged (which is structurally guaranteed here since a rerun only ever
supplies study_generation_id - there is no parameter that can change what gets evaluated).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from src.backtest.backtest_runner import build_scenario_report, load_trades_for_range
from src.backtest.execution_simulator import simulate_trades
from src.backtest.metrics import bucket_by_quantile
from src.backtest.policy import (
    DIRECTION_NONE,
    NeutralReturnEstimates,
    compute_barrier_distances_bps,
    compute_ev_bps,
    decide_directions,
)
from src.candles.candle_builder import DEFAULT_INTERVAL_MS
from src.common.artifacts import (
    clear_orphan_staging,
    ensure_valid_bundle_or_quarantine,
    publish_atomically,
    staging_dir_for,
)
from src.common.hashing import content_hash, file_sha256, short_hash
from src.common.paths import (
    BRONZE_ROOT,
    CANDLES_ROOT,
    DATASETS_ROOT,
    FEATURES_ROOT,
    FUNDING_ROOT,
    LABELS_ROOT,
    REPORTS_ROOT,
    SILVER_ROOT,
)
from src.features.build import load_candles_for_range
from src.features.scalars import SCALAR_FEATURE_NAMES
from src.final_test.final_fold import FINAL_FOLD_DEFINITION_FILENAME, final_fold_artifact_dir
from src.final_test.freeze import load_study_generation
from src.final_test.holdout_dataset import assemble_holdout_sequence_dataset
from src.funding.manifest import load_funding_rates_covering
from src.labels.build import LABEL_CONFIG_FILENAME, label_artifact_dir
from src.labels.triple_barrier import LabelConfig, compute_sigma_label
from src.models.calibration import TemperatureCalibration, apply_temperature
from src.models.inference import load_cnn_gru_checkpoint
from src.models.training_loop import predict_logits, select_device

FINAL_TEST_REPORT_FILENAME = "final_test_report.json"
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"


class FinalTestArtifactValidationError(RuntimeError):
    """The staged final_test_report.json failed reload/consistency validation - never
    published."""


class HoldoutResultExposedError(RuntimeError):
    """Wraps ANY exception raised from the moment HOLDOUT data is first accessed onward
    (governance fix per external review: a failure here may already have computed real
    holdout-derived predictions/metrics - even if nothing was ultimately published, that is NOT
    the same as "no usable result" and must NEVER be silently retriable). The caller
    (webapp.backend.app.tasks.run_final_test_task) treats this exception type as
    FAILURE_WITH_USABLE_RESULT, which permanently closes the study generation exactly like a
    successful run - only an exception raised strictly BEFORE this point (loading the frozen
    study_generation.json itself) can ever be classified as a genuine, retriable
    OPERATIONAL_FAILURE. Conservative by design: an unrecognized/unexpected exception type is
    wrapped here too, never assumed safe."""


def final_test_artifact_dir(reports_root: Path, symbol: str, study_generation_id: str,
                             attempt: int = 1) -> Path:
    """Keyed by (study_generation_id, attempt) - NOT purely study_generation_id. Unlike every
    other artifact in this project, a final_test_report.json is not content-addressed: it
    carries a wall-clock execution_timestamp_utc and can legitimately produce different results
    across runs (e.g. more raw-trade coverage becoming available between an initial run and an
    authorized operational-failure reopen, FR-E). src.common.artifacts.publish_atomically
    silently DISCARDS a republish attempt when its target directory already exists (correct for
    genuinely content-addressed artifacts, wrong here) - so `attempt` must vary per real
    execution, or a legitimate reopen would recompute everything and then silently keep the
    STALE report. Every attempt's report is preserved permanently for the audit trail (FR-E:
    "store final-test request hash... execution timestamp")."""
    return (reports_root / "final_tests" / f"symbol={symbol}"
            / f"artifact={study_generation_id}-attempt{attempt}")


def run_final_test(
    symbol: str, study_generation_id: str, *, attempt: int = 1,
    code_version: str = "v1", reports_root: Path = REPORTS_ROOT, datasets_root: Path = DATASETS_ROOT,
    features_root: Path = FEATURES_ROOT, candles_root: Path = CANDLES_ROOT,
    bronze_root: Path = BRONZE_ROOT, silver_root: Path = SILVER_ROOT, funding_root: Path = FUNDING_ROOT,
    labels_root: Path = LABELS_ROOT, run_id: str | None = None, block_bootstrap_resamples: int = 500,
    progress_cb=None,
) -> dict:
    def report_stage(stage: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, 0, None)

    report_stage("loading_study_generation")
    study_generation = load_study_generation(symbol, study_generation_id, reports_root=reports_root)
    frozen = study_generation["frozen_decisions"]

    # Governance fix (external review): everything from here on touches sealed HOLDOUT data.
    # ANY exception past this point - expected or not - is wrapped as HoldoutResultExposedError,
    # which the task layer treats as FAILURE_WITH_USABLE_RESULT (permanently closes the study
    # generation, exactly like a success). Only a failure loading the frozen record itself
    # (above this line) can ever be a genuine, retriable OPERATIONAL_FAILURE.
    try:
        return _execute_against_holdout(
            symbol, study_generation_id, frozen, attempt=attempt, code_version=code_version,
            reports_root=reports_root, datasets_root=datasets_root, features_root=features_root,
            candles_root=candles_root, bronze_root=bronze_root, silver_root=silver_root,
            funding_root=funding_root, labels_root=labels_root, run_id=run_id,
            block_bootstrap_resamples=block_bootstrap_resamples, report_stage=report_stage,
        )
    except Exception as exc:  # noqa: BLE001 - deliberately catches everything, see docstring
        raise HoldoutResultExposedError(str(exc)) from exc


def _execute_against_holdout(
    symbol: str, study_generation_id: str, frozen: dict, *, attempt: int, code_version: str,
    reports_root: Path, datasets_root: Path, features_root: Path, candles_root: Path,
    bronze_root: Path, silver_root: Path, funding_root: Path, labels_root: Path,
    run_id: str | None, block_bootstrap_resamples: int, report_stage,
) -> dict:
    final_fold_artifact_id = frozen["final_fold_artifact_id"]
    feature_artifact_id = frozen["feature_artifact_id"]
    sequence_length = frozen["sequence_length"]
    class_order = frozen["class_order"]
    idx_up, idx_down, idx_neutral = (class_order.index("UP"), class_order.index("DOWN"),
                                      class_order.index("NEUTRAL"))
    holdout_start_ms = frozen["holdout_start_ms"]
    holdout_end_ms = frozen["holdout_end_ms"]
    cost_values = frozen["cost_values"]
    latency_scenario_ms = frozen["latency_scenario_ms"]

    final_fold_dir = final_fold_artifact_dir(datasets_root, symbol, final_fold_artifact_id)
    final_fold_definition = json.loads((final_fold_dir / FINAL_FOLD_DEFINITION_FILENAME).read_text())
    fit_start_ms = final_fold_definition["fold_window"]["fit_start_ms"]

    report_stage("assembling_holdout_dataset")
    holdout = assemble_holdout_sequence_dataset(
        symbol, final_fold_artifact_id, feature_artifact_id, class_order, sequence_length,
        reject_sequences_with_invalid_candles=frozen["reject_sequences_with_invalid_candles"],
        datasets_root=datasets_root, features_root=features_root,
    )

    report_stage("loading_checkpoint")
    loaded = load_cnn_gru_checkpoint(symbol, frozen["cnn_gru_artifact_id"], frozen["variant"],
                                      frozen["seed"], reports_root=reports_root)
    # The FROZEN temperature - never fit_temperature (which would re-tune against holdout logits).
    temperature = TemperatureCalibration(temperature=frozen["temperature"])

    report_stage("scoring_model")
    device = select_device()
    holdout_logits = predict_logits(loaded.model, holdout.scalar_scaled, holdout.footprint, device=device)
    holdout_proba = apply_temperature(holdout_logits, temperature)

    holdout_u_bps, holdout_l_bps = compute_barrier_distances_bps(
        holdout.entry_reference_price, holdout.upper_price, holdout.lower_price)

    volume_idx = SCALAR_FEATURE_NAMES.index("volume_surprise")
    volatility_idx = SCALAR_FEATURE_NAMES.index("volatility_ratio_short_long")
    holdout_volume_regime = bucket_by_quantile(holdout.scalar_scaled[:, -1, volume_idx])
    holdout_volatility_regime = bucket_by_quantile(holdout.scalar_scaled[:, -1, volatility_idx])
    holdout_barrier_bucket = bucket_by_quantile((holdout_u_bps + holdout_l_bps) / 2.0)
    holdout_confidence = holdout_proba.max(axis=1)
    holdout_confidence_bucket = bucket_by_quantile(holdout_confidence)

    # The FROZEN EV policy - never fit_ev_policy (which would re-tune the threshold against
    # holdout outcomes). Neutral-return estimates and minimum_ev_bps come straight from the
    # study_generation record, fit once, before this run, on the calibration_tail only.
    neutral = NeutralReturnEstimates(
        neutral_long_return_bps=frozen["neutral_long_return_bps"],
        neutral_short_return_bps=frozen["neutral_short_return_bps"],
        n_neutral_samples=frozen["n_neutral_samples"],
    )
    holdout_ev_long, holdout_ev_short = compute_ev_bps(
        holdout_proba[:, idx_up], holdout_proba[:, idx_down], holdout_proba[:, idx_neutral],
        holdout_u_bps, holdout_l_bps, neutral, frozen["round_trip_cost_bps"],
    )
    directions = decide_directions(holdout_ev_long, holdout_ev_short, frozen["minimum_ev_bps"])
    signal_mask = np.array([d != DIRECTION_NONE for d in directions])
    sig_idx = np.flatnonzero(signal_mask)

    label_artifact_id = frozen["label_artifact_id"]
    label_dir = label_artifact_dir(labels_root, symbol, label_artifact_id)
    label_config_json = json.loads((label_dir / LABEL_CONFIG_FILENAME).read_text())
    label_config_dict = label_config_json["label_config"]

    report_stage("loading_holdout_trades")
    trade_time_ms, trade_id, trade_price, coverage_end_ms = load_trades_for_range(
        symbol, holdout_start_ms, holdout_end_ms, latency_scenario_ms, label_config_dict,
        bronze_root=bronze_root, candles_root=candles_root, silver_root=silver_root,
    )
    candles = load_candles_for_range(symbol, fit_start_ms, holdout_end_ms, candles_root)
    sigma_full = compute_sigma_label(candles, label_config_dict["label_volatility_half_life"])
    grid_start = int(candles.column("candle_start_ms")[0].as_py())
    holdout_grid_idx = (holdout.candle_start_ms - grid_start) // DEFAULT_INTERVAL_MS
    sigma_holdout = sigma_full[holdout_grid_idx]

    report_stage("executing")
    funding_table = load_funding_rates_covering(symbol, holdout_start_ms, holdout_end_ms,
                                                 funding_root=funding_root)
    scenario_label_config = LabelConfig(**{**label_config_dict, "entry_latency_ms": latency_scenario_ms})
    if len(sig_idx) == 0:
        trade_result = None
    else:
        trade_result = simulate_trades(
            holdout.candle_start_ms[sig_idx], holdout.decision_time_ms[sig_idx],
            [directions[i] for i in sig_idx], sigma_holdout[sig_idx],
            trade_time_ms, trade_id, trade_price, scenario_label_config, coverage_end_ms,
            cost_values, funding_table,
        )

    scenario_report = build_scenario_report(
        trade_result, holdout_start_ms, holdout_end_ms, frozen["cost_scenario"],
        frozen["cost_provenance"], funding_table is not None, block_bootstrap_resamples,
        sig_idx=sig_idx, volume_regime_all=holdout_volume_regime,
        volatility_regime_all=holdout_volatility_regime, barrier_bucket_all=holdout_barrier_bucket,
        confidence_bucket_all=holdout_confidence_bucket,
    )

    report_stage("hashing")
    request_hash = short_hash({"study_generation_id": study_generation_id, "attempt": attempt,
                                "code_version": code_version})
    prediction_file_hash = short_hash({
        "decision_time_ms": holdout.decision_time_ms.tolist(),
        "proba": holdout_proba.tolist(),
    })
    trade_ledger_hash = short_hash(scenario_report["trade_ledger"])

    artifact_id = f"{study_generation_id}-attempt{attempt}"
    report_dict = {
        "symbol": symbol,
        "study_generation_id": study_generation_id,
        "attempt": attempt,
        "code_version": code_version,
        "execution_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "request_hash": request_hash,
        "prediction_file_hash": prediction_file_hash,
        "trade_ledger_hash": trade_ledger_hash,
        "frozen_decisions": frozen,
        "n_holdout_sequences": holdout.n,
        **scenario_report,
    }
    report_dict["report_hash"] = content_hash(report_dict)

    final_dir = final_test_artifact_dir(reports_root, symbol, study_generation_id, attempt)
    symbol_dir = reports_root / "final_tests" / f"symbol={symbol}"
    clear_orphan_staging(symbol_dir, artifact_id)
    staging = staging_dir_for(symbol_dir, artifact_id, run_id)
    staging.mkdir(parents=True)
    (staging / FINAL_TEST_REPORT_FILENAME).write_text(
        json.dumps(report_dict, indent=2, sort_keys=True, default=str))

    _validate_final_test_staging(staging, study_generation_id)

    bundle_manifest = {
        "artifact_id": artifact_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": {FINAL_TEST_REPORT_FILENAME: file_sha256(str(staging / FINAL_TEST_REPORT_FILENAME))},
    }
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text(json.dumps(bundle_manifest, indent=2, sort_keys=True))
    publish_atomically(staging, final_dir)

    return json.loads((final_dir / FINAL_TEST_REPORT_FILENAME).read_text())


def _validate_final_test_staging(staging: Path, study_generation_id: str) -> None:
    try:
        report = json.loads((staging / FINAL_TEST_REPORT_FILENAME).read_text())
    except Exception as exc:  # noqa: BLE001
        raise FinalTestArtifactValidationError(
            f"staged final_test_report.json failed to reload: {exc}") from exc
    if report.get("study_generation_id") != study_generation_id:
        raise FinalTestArtifactValidationError("study_generation_id mismatch")
    for key in ("request_hash", "prediction_file_hash", "trade_ledger_hash", "report_hash",
                "execution_timestamp_utc", "economic_metrics", "trade_ledger", "cost_provenance"):
        if key not in report:
            raise FinalTestArtifactValidationError(f"final_test_report.json is missing {key!r}")


def list_final_test_reports(reports_root: Path = REPORTS_ROOT) -> list[dict]:
    from src.common.artifacts import STAGING_PREFIX, verify_bundle

    reports = []
    root = reports_root / "final_tests"
    if not root.exists():
        return reports
    for report_path in root.rglob(FINAL_TEST_REPORT_FILENAME):
        if STAGING_PREFIX in str(report_path):
            continue
        artifact_dir_path = report_path.parent
        artifact_id = artifact_dir_path.name.split("=", 1)[-1]
        if not verify_bundle(artifact_dir_path, artifact_id):
            continue
        reports.append(json.loads(report_path.read_text()))
    return reports
