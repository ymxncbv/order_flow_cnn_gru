"""Milestone 8's Freeze operation (systemplan.txt Phase 8; FR-E's study-generation record).

Freeze captures an IMMUTABLE record of every frozen decision (feature/label/fold artifacts,
sequence length, model architecture/training config, the frozen temperature, the frozen EV
policy, the chosen cost/latency scenario, the holdout range, the git commit, the config
revision) over artifacts that ALREADY exist (a "frozen_candidate"-stage CNN-GRU checkpoint
trained on a Milestone 8 final-fold artifact - see src.final_test.final_fold). It does not
retrain anything.

The frozen EV policy is fit HERE, directly, rather than by going through
src.backtest.backtest_runner.run_backtest: that function requires a real, non-empty
outer_evaluation segment (raises InsufficientOuterDataError otherwise), and the final fold
deliberately has none. fit_frozen_policy below reuses the exact same building blocks
(assemble_sequence_dataset, load_cnn_gru_checkpoint, apply_temperature, fit_ev_policy) that
run_backtest itself uses for its own inner_calibration policy fit - just called directly against
the final fold's calibration_tail (=SEGMENT_INNER) segment, with no outer trade-ledger execution
attached (that only happens once, later, inside src.final_test.final_test_runner, against the
sealed HOLDOUT segment).

Mutable governance state (OPEN -> CLOSED, single-use enforcement) is NOT part of this artifact -
see webapp.backend.app.models.StudyGeneration. This module only ever produces the immutable,
content-addressed study_generation.json describing WHAT was frozen; whether the one-shot final
test has already consumed it lives in the orchestration database, exactly like ConfigRevision's
draft/committed status does.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from src.backtest.backtest_runner import resolve_cost_scenarios
from src.backtest.policy import EVPolicyParams, fit_ev_policy
from src.common.artifacts import (
    clear_orphan_staging,
    ensure_valid_bundle_or_quarantine,
    publish_atomically,
    staging_dir_for,
    verify_bundle,
)
from src.common.git_info import git_commit
from src.common.hashing import file_sha256, short_hash
from src.common.paths import DATASETS_ROOT, FEATURES_ROOT, FUNDING_ROOT, REPORTS_ROOT
from src.final_test.final_fold import FINAL_FOLD_DEFINITION_FILENAME, final_fold_artifact_dir
from src.funding.manifest import load_funding_rates_covering
from src.labels.purged_folds import SEGMENT_INNER
from src.models.calibration import TemperatureCalibration, apply_temperature
from src.models.dataset import assemble_sequence_dataset
from src.models.inference import load_cnn_gru_checkpoint, peek_cnn_gru_report
from src.models.training_loop import predict_logits, select_device

STUDY_GENERATION_REPORT_FILENAME = "study_generation.json"
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"


class FreezeValidationError(RuntimeError):
    """A freeze request references artifacts that don't exist, don't match each other, or
    names a cost/latency scenario that isn't configured for the referenced backtest costs."""


class StudyGenerationArtifactValidationError(RuntimeError):
    """The staged study_generation.json bundle failed reload/consistency validation - never
    published."""


def study_generation_artifact_dir(reports_root: Path, symbol: str, study_generation_id: str) -> Path:
    return reports_root / "study_generations" / f"symbol={symbol}" / f"artifact={study_generation_id}"


def compute_study_generation_id(
    final_fold_artifact_id: str, feature_artifact_id: str, cnn_gru_artifact_id: str,
    variant: str, seed: int, cost_scenario: str, cost_values: dict, latency_scenario_ms: int,
    config_revision_id: str | None, git_commit_hash: str | None, code_version: str,
) -> str:
    return short_hash({
        "final_fold_artifact_id": final_fold_artifact_id,
        "feature_artifact_id": feature_artifact_id,
        "cnn_gru_artifact_id": cnn_gru_artifact_id,
        "variant": variant,
        "seed": seed,
        "cost_scenario": cost_scenario,
        "cost_values": cost_values,
        "latency_scenario_ms": latency_scenario_ms,
        "config_revision_id": config_revision_id,
        "git_commit": git_commit_hash,
        "code_version": code_version,
    })


def fit_frozen_policy(
    symbol: str, final_fold_artifact_id: str, feature_artifact_id: str,
    cnn_gru_artifact_id: str, variant: str, seed: int, sequence_length: int,
    class_order: list[str], reject_sequences_with_invalid_candles: bool,
    cost_values: dict, funding_table, *,
    datasets_root: Path = DATASETS_ROOT, features_root: Path = FEATURES_ROOT,
    reports_root: Path = REPORTS_ROOT,
) -> EVPolicyParams:
    """Fits the EV policy (25) on the final fold's calibration_tail (=SEGMENT_INNER), reusing
    the same building blocks src.backtest.backtest_runner.run_backtest uses for a regular dev
    fold's inner_calibration policy fit - see module docstring for why run_backtest itself isn't
    called."""
    loaded = load_cnn_gru_checkpoint(symbol, cnn_gru_artifact_id, variant, seed,
                                      reports_root=reports_root)
    temperature = TemperatureCalibration(temperature=loaded.run["temperature"])
    idx_up, idx_down, idx_neutral = (class_order.index("UP"), class_order.index("DOWN"),
                                      class_order.index("NEUTRAL"))

    assembled = assemble_sequence_dataset(
        symbol, final_fold_artifact_id, feature_artifact_id, class_order, sequence_length,
        reject_sequences_with_invalid_candles=reject_sequences_with_invalid_candles,
        datasets_root=datasets_root, features_root=features_root,
        fold_definition_filename=FINAL_FOLD_DEFINITION_FILENAME,
    )
    inner = assembled.segments[SEGMENT_INNER]

    device = select_device()
    inner_logits = predict_logits(loaded.model, inner.scalar_scaled, inner.footprint, device=device)
    inner_proba = apply_temperature(inner_logits, temperature)

    label_valid_inner = np.ones(inner.n, dtype=bool)  # assembled segments are already sample_valid-filtered

    return fit_ev_policy(
        inner_proba[:, idx_up], inner_proba[:, idx_down], inner_proba[:, idx_neutral],
        label_valid_inner, inner.label, inner.entry_reference_price, inner.upper_price,
        inner.lower_price, inner.max_favorable_excursion_bps, inner.max_adverse_excursion_bps,
        inner.return_at_time_barrier_bps, inner.entry_reference_time_ms,
        inner.label_end_time_ms, cost_values, funding_table,
    )


def build_study_generation_record(
    symbol: str, final_fold_artifact_id: str, feature_artifact_id: str,
    cnn_gru_artifact_id: str, variant: str, seed: int, costs_config: dict,
    cost_scenario_values: dict[str, dict], cost_scenario: str, latency_scenario_ms: int,
    config_revision_id: str | None, *,
    code_version: str = "v1", datasets_root: Path = DATASETS_ROOT,
    features_root: Path = FEATURES_ROOT, funding_root: Path = FUNDING_ROOT,
    reports_root: Path = REPORTS_ROOT,
) -> dict:
    """Validates every referenced artifact and assembles the frozen-decision dict. Raises
    FreezeValidationError on any mismatch (fail closed - a freeze must never silently proceed
    against an inconsistent artifact chain)."""
    final_fold_dir = final_fold_artifact_dir(datasets_root, symbol, final_fold_artifact_id)
    if not verify_bundle(final_fold_dir, final_fold_artifact_id):
        raise FreezeValidationError(
            f"final fold artifact {final_fold_artifact_id} at {final_fold_dir} is missing or "
            "fails hash verification"
        )
    final_fold_definition = json.loads((final_fold_dir / FINAL_FOLD_DEFINITION_FILENAME).read_text())
    if final_fold_definition["symbol"] != symbol:
        raise FreezeValidationError(
            f"final fold symbol {final_fold_definition['symbol']!r} != requested {symbol!r}")

    cnn_gru_report = peek_cnn_gru_report(symbol, cnn_gru_artifact_id, reports_root=reports_root)
    if cnn_gru_report["fold_artifact_id"] != final_fold_artifact_id:
        raise FreezeValidationError(
            f"cnn_gru artifact {cnn_gru_artifact_id} was trained on fold "
            f"{cnn_gru_report['fold_artifact_id']!r}, not the requested final fold "
            f"{final_fold_artifact_id!r}"
        )
    if cnn_gru_report["feature_artifact_id"] != feature_artifact_id:
        raise FreezeValidationError(
            f"cnn_gru artifact {cnn_gru_artifact_id} was trained on feature artifact "
            f"{cnn_gru_report['feature_artifact_id']!r}, not the requested "
            f"{feature_artifact_id!r}"
        )
    if cnn_gru_report["stage"] != "frozen_candidate":
        raise FreezeValidationError(
            f"cnn_gru artifact {cnn_gru_artifact_id} was trained at stage "
            f"{cnn_gru_report['stage']!r}, not 'frozen_candidate' - only a genuine frozen-"
            "candidate training run (maximized pre-holdout fit) may be frozen"
        )
    runs = cnn_gru_report.get("seed_runs", {}).get(variant)
    if not runs:
        raise FreezeValidationError(
            f"loss variant {variant!r} not present in cnn_gru artifact {cnn_gru_artifact_id}"
        )
    run = next((r for r in runs if r["seed"] == seed), None)
    if run is None:
        raise FreezeValidationError(
            f"seed {seed} not present for variant {variant!r} in cnn_gru artifact "
            f"{cnn_gru_artifact_id}"
        )

    resolved_costs, cost_provenance = resolve_cost_scenarios(costs_config, cost_scenario_values)
    if cost_scenario not in resolved_costs:
        raise FreezeValidationError(
            f"cost_scenario {cost_scenario!r} is not one of {sorted(resolved_costs)}")
    cost_values = resolved_costs[cost_scenario]

    fold_window = final_fold_definition["fold_window"]
    funding_table = load_funding_rates_covering(
        symbol, fold_window["calibration_tail_start_ms"], fold_window["calibration_tail_end_ms"],
        funding_root=funding_root)

    policy = fit_frozen_policy(
        symbol, final_fold_artifact_id, feature_artifact_id, cnn_gru_artifact_id, variant, seed,
        cnn_gru_report["sequence_length"], cnn_gru_report["class_order"],
        cnn_gru_report["reject_sequences_with_invalid_candles"], cost_values, funding_table,
        datasets_root=datasets_root, features_root=features_root, reports_root=reports_root,
    )

    git_commit_hash = git_commit()
    study_generation_id = compute_study_generation_id(
        final_fold_artifact_id, feature_artifact_id, cnn_gru_artifact_id, variant, seed,
        cost_scenario, cost_values, latency_scenario_ms, config_revision_id, git_commit_hash,
        code_version,
    )

    return {
        "study_generation_id": study_generation_id,
        "symbol": symbol,
        "code_version": code_version,
        "git_commit": git_commit_hash,
        "config_revision_id": config_revision_id,
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "frozen_decisions": {
            "final_fold_artifact_id": final_fold_artifact_id,
            "feature_artifact_id": feature_artifact_id,
            "label_artifact_id": final_fold_definition["label_artifact_id"],
            "cnn_gru_artifact_id": cnn_gru_artifact_id,
            "variant": variant,
            "seed": seed,
            "sequence_length": cnn_gru_report["sequence_length"],
            "class_order": cnn_gru_report["class_order"],
            "reject_sequences_with_invalid_candles":
                cnn_gru_report["reject_sequences_with_invalid_candles"],
            "model_config": cnn_gru_report["model_config"],
            "training_config": cnn_gru_report["training_config"],
            "temperature": run["temperature"],
            "cost_scenario": cost_scenario,
            "cost_values": cost_values,
            "cost_provenance": cost_provenance[cost_scenario],
            "latency_scenario_ms": latency_scenario_ms,
            "minimum_ev_bps": policy.minimum_ev_bps,
            "neutral_long_return_bps": policy.neutral_long_return_bps,
            "neutral_short_return_bps": policy.neutral_short_return_bps,
            "n_neutral_samples": policy.n_neutral_samples,
            "round_trip_cost_bps": policy.round_trip_cost_bps,
            "holdout_start_ms": final_fold_definition["holdout_start_ms"],
            "holdout_end_ms": final_fold_definition["holdout_end_ms"],
        },
    }


def _validate_study_generation_staging(staging: Path, study_generation_id: str) -> None:
    try:
        record = json.loads((staging / STUDY_GENERATION_REPORT_FILENAME).read_text())
    except Exception as exc:  # noqa: BLE001
        raise StudyGenerationArtifactValidationError(
            f"staged study_generation.json failed to reload: {exc}") from exc
    if record.get("study_generation_id") != study_generation_id:
        raise StudyGenerationArtifactValidationError("study_generation_id mismatch")
    required_decision_keys = {
        "final_fold_artifact_id", "feature_artifact_id", "cnn_gru_artifact_id", "variant",
        "seed", "temperature", "cost_scenario", "cost_values", "cost_provenance",
        "latency_scenario_ms", "minimum_ev_bps", "holdout_start_ms", "holdout_end_ms",
    }
    missing = required_decision_keys - set(record.get("frozen_decisions", {}).keys())
    if missing:
        raise StudyGenerationArtifactValidationError(
            f"frozen_decisions is missing required keys: {missing}")


def freeze_study_generation(record: dict, *, reports_root: Path = REPORTS_ROOT,
                             run_id: str | None = None) -> dict:
    """Stages/validates/publishes the content-addressed study_generation.json - a repeated
    freeze call with identical inputs is a harmless idempotent no-op (this is NOT the single-use
    governance gate; that lives in webapp.backend.app.models.StudyGeneration.status, checked by
    the API layer before a final-test run, never here)."""
    study_generation_id = record["study_generation_id"]
    symbol = record["symbol"]
    final_dir = study_generation_artifact_dir(reports_root, symbol, study_generation_id)
    if ensure_valid_bundle_or_quarantine(final_dir, study_generation_id):
        return json.loads((final_dir / STUDY_GENERATION_REPORT_FILENAME).read_text())

    symbol_dir = reports_root / "study_generations" / f"symbol={symbol}"
    clear_orphan_staging(symbol_dir, study_generation_id)
    staging = staging_dir_for(symbol_dir, study_generation_id, run_id)
    staging.mkdir(parents=True)
    (staging / STUDY_GENERATION_REPORT_FILENAME).write_text(
        json.dumps(record, indent=2, sort_keys=True, default=str))

    _validate_study_generation_staging(staging, study_generation_id)

    bundle_manifest = {
        "artifact_id": study_generation_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": {STUDY_GENERATION_REPORT_FILENAME: file_sha256(str(staging / STUDY_GENERATION_REPORT_FILENAME))},
    }
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text(json.dumps(bundle_manifest, indent=2, sort_keys=True))
    publish_atomically(staging, final_dir)

    return json.loads((final_dir / STUDY_GENERATION_REPORT_FILENAME).read_text())


def load_study_generation(symbol: str, study_generation_id: str,
                           reports_root: Path = REPORTS_ROOT) -> dict:
    final_dir = study_generation_artifact_dir(reports_root, symbol, study_generation_id)
    if not verify_bundle(final_dir, study_generation_id):
        raise FreezeValidationError(
            f"study generation {study_generation_id} at {final_dir} is missing or fails hash "
            "verification"
        )
    return json.loads((final_dir / STUDY_GENERATION_REPORT_FILENAME).read_text())


def list_study_generations(reports_root: Path = REPORTS_ROOT) -> list[dict]:
    from src.common.artifacts import STAGING_PREFIX

    reports = []
    root = reports_root / "study_generations"
    if not root.exists():
        return reports
    for path in root.rglob(STUDY_GENERATION_REPORT_FILENAME):
        if STAGING_PREFIX in str(path):
            continue
        reports.append(json.loads(path.read_text()))
    return reports
