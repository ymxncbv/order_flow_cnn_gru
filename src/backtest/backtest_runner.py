"""BacktestRunner (systemplan.txt component 17's economic half; Milestone 7).

Ties together a trained CNN-GRU checkpoint (Milestone 6), the EV policy (fit on
inner_calibration only, FR-D), and the ExecutionSimulator (run on outer_evaluation across the
full cost x latency scenario matrix - 24.7, 17.2), producing per-scenario trade ledgers,
equity curves, drawdown reports, economic metrics (27.2), stability breakdowns (27.3), and
block-bootstrap CIs (27.4) - with an explicit cost-provenance tag (FR-F) on every scenario.

One backtest artifact = one (cnn_gru_artifact_id, variant, seed) model, evaluated across every
(cost_scenario, latency_scenario) combination in a single report - the same "one report, many
sub-results" shape used since Milestone 5's baseline comparison table.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.backtest.execution_simulator import enforce_one_position_at_a_time, simulate_trades
from src.backtest.metrics import (
    block_bootstrap_cis,
    breakdown_by,
    bucket_by_quantile,
    calendar_quarter,
    calendar_year,
    compute_drawdown_bps,
    compute_economic_metrics,
    compute_equity_curve,
    hour_of_day,
)
from src.backtest.policy import (
    DIRECTION_NONE,
    NeutralReturnEstimates,
    compute_barrier_distances_bps,
    compute_ev_bps,
    decide_directions,
    fit_ev_policy,
)
from src.candles.candle_builder import DEFAULT_INTERVAL_MS
from src.common.artifacts import (
    clear_orphan_staging,
    ensure_valid_bundle_or_quarantine,
    publish_atomically,
    staging_dir_for,
)
from src.common.hashing import file_sha256, short_hash
from src.features.scalars import SCALAR_FEATURE_NAMES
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
from src.features.build import _months_in_range, load_candles_for_range
from src.funding.manifest import load_funding_rates_covering
from src.labels.build import LABEL_CONFIG_FILENAME, _horizon_tail_ms, _load_month_trades, label_artifact_dir
from src.labels.purged_folds import FOLD_DEFINITION_FILENAME, SEGMENT_INNER, SEGMENT_OUTER
from src.labels.purged_folds import fold_artifact_dir as _fold_artifact_dir
from src.labels.triple_barrier import LabelConfig, compute_sigma_label
from src.models.calibration import TemperatureCalibration, apply_temperature
from src.models.dataset import assemble_sequence_dataset
from src.models.inference import load_cnn_gru_checkpoint, peek_cnn_gru_report
from src.models.training_loop import predict_logits, select_device

BACKTEST_REPORT_FILENAME = "backtest_report.json"
ARTIFACT_MANIFEST_FILENAME = "artifact_manifest.json"

REQUIRED_COST_FIELDS = ["fee_entry_bps", "fee_exit_bps", "half_spread_entry_bps",
                        "half_spread_exit_bps", "market_impact_entry_bps",
                        "market_impact_exit_bps", "funding_allowance_bps"]

PROVENANCE_EXPLICIT = "explicit_config"
PROVENANCE_AUTO_LOW = "auto_derived_0.5x_base_costs"
PROVENANCE_AUTO_BASE = "auto_derived_1x_base_costs"
PROVENANCE_AUTO_STRESS = "auto_derived_2x_base_costs"

_AUTO_SCALE = {"low": 0.5, "base": 1.0, "stress": 2.0}


class BacktestArtifactValidationError(RuntimeError):
    """The staged backtest report failed reload/consistency validation - never published."""


class InsufficientOuterDataError(RuntimeError):
    """outer_evaluation has zero assembled sequences - cannot backtest."""


def resolve_cost_scenarios(costs_config: dict, cost_scenario_values: dict[str, dict],
                            ) -> tuple[dict[str, dict], dict[str, str]]:
    """FR-F: an explicit per-scenario config always wins; otherwise low/base/stress are
    auto-derived by scaling the single `costs:` section (0.5x/1x/2x) - a disclosed, auditable
    default, tagged as "auto_derived", never presented as "measured"."""
    resolved: dict[str, dict] = {}
    provenance: dict[str, str] = {}
    for scenario in ("low", "base", "stress"):
        if scenario in cost_scenario_values:
            resolved[scenario] = dict(cost_scenario_values[scenario])
            provenance[scenario] = PROVENANCE_EXPLICIT
        else:
            missing = [f for f in REQUIRED_COST_FIELDS if not isinstance(costs_config.get(f), (int, float))
                       or isinstance(costs_config.get(f), bool)]
            if missing:
                raise ValueError(
                    f"cannot auto-derive cost scenario {scenario!r}: costs.{missing} are not "
                    "configured numeric values"
                )
            scale = _AUTO_SCALE[scenario]
            resolved[scenario] = {f: costs_config[f] * scale for f in REQUIRED_COST_FIELDS}
            provenance[scenario] = {"low": PROVENANCE_AUTO_LOW, "base": PROVENANCE_AUTO_BASE,
                                     "stress": PROVENANCE_AUTO_STRESS}[scenario]
    return resolved, provenance


def backtest_artifact_dir(reports_root: Path, symbol: str, artifact_id: str) -> Path:
    return reports_root / "backtests" / f"symbol={symbol}" / f"artifact={artifact_id}"


def compute_funding_fingerprint(funding_table) -> str:
    """Included in backtest identity so that ingesting NEW funding data (previously absent,
    or a range extension) after an earlier backtest ran forces a fresh computation instead of
    silently reusing a report computed under the old (e.g. conservative-allowance) provenance
    - the exact "stale artifact reuse" failure mode this project's reviews have repeatedly
    caught elsewhere (labels/folds/features)."""
    if funding_table is None or funding_table.num_rows == 0:
        return "none"
    return short_hash({
        "funding_time_ms": funding_table.column("funding_time_ms").to_pylist(),
        "funding_rate": funding_table.column("funding_rate").to_pylist(),
    })


def compute_backtest_artifact_id(cnn_gru_artifact_id: str, variant: str, seed: int,
                                  cost_scenario_values: dict, latency_scenarios_ms: list[int],
                                  funding_fingerprint: str, code_version: str) -> str:
    return short_hash({
        "cnn_gru_artifact_id": cnn_gru_artifact_id, "variant": variant, "seed": seed,
        "cost_scenario_values": cost_scenario_values, "latency_scenarios_ms": latency_scenarios_ms,
        "funding_fingerprint": funding_fingerprint, "code_version": code_version,
    })


def load_trades_for_range(symbol: str, range_start_ms: int, range_end_ms: int,
                           max_latency_ms: int, label_config_dict: dict, *,
                           bronze_root: Path, candles_root: Path, silver_root: Path,
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Month-chunked load of raw (time, id, price) covering [range_start_ms, range_end_ms) plus
    a bounded tail (same sizing logic as label building - src.labels.build._horizon_tail_ms), so
    the barrier scan has real trade coverage through every possible resolution point regardless
    of which latency scenario is under test. Coverage end is VERIFIED from the actually
    observed last trade, not the nominal request (Milestone 4 review's fix, reused here).

    Pure utility with no outer-evaluation-specific or holdout-specific logic at all - shared by
    src.backtest.backtest_runner (outer_evaluation) and src.final_test.final_test_runner
    (HOLDOUT), safe to reuse verbatim in both."""
    tail_template = LabelConfig(**{**label_config_dict, "entry_latency_ms": max_latency_ms})
    tail_ms = _horizon_tail_ms(tail_template)

    months = _months_in_range(range_start_ms, range_end_ms)
    arrays = {"transact_time_ms": [], "agg_trade_id": [], "price": []}
    for year, month in months:
        month_arrays = _load_month_trades(symbol, year, month, bronze_root=bronze_root,
                                           candles_root=candles_root, silver_root=silver_root)
        for c in arrays:
            arrays[c].append(month_arrays[c])
    coverage_end = range_end_ms
    last_year, last_month = months[-1]
    next_year, next_month = (last_year + 1, 1) if last_month == 12 else (last_year, last_month + 1)
    nominal_cutoff = range_end_ms + tail_ms
    tail = _load_month_trades(symbol, next_year, next_month, bronze_root=bronze_root,
                               candles_root=candles_root, silver_root=silver_root,
                               max_time_ms=nominal_cutoff)
    if len(tail["transact_time_ms"]):
        for c in arrays:
            arrays[c].append(tail[c])
        tail_last = int(tail["transact_time_ms"][-1])
        coverage_end = nominal_cutoff if tail_last >= nominal_cutoff else tail_last + 1

    trade_time_ms = np.concatenate(arrays["transact_time_ms"])
    trade_id = np.concatenate(arrays["agg_trade_id"])
    trade_price = np.concatenate(arrays["price"])
    return trade_time_ms, trade_id, trade_price, coverage_end


@dataclass
class BacktestBuildResult:
    symbol: str
    artifact_id: str
    cnn_gru_artifact_id: str
    variant: str
    seed: int
    report_path: str
    reused_existing: bool = False


def run_backtest(
    symbol: str, cnn_gru_artifact_id: str, variant: str, seed: int, costs_config: dict,
    cost_scenario_values: dict[str, dict], latency_scenarios_ms: list[int], *,
    code_version: str = "v1", reports_root: Path = REPORTS_ROOT, datasets_root: Path = DATASETS_ROOT,
    features_root: Path = FEATURES_ROOT, candles_root: Path = CANDLES_ROOT,
    bronze_root: Path = BRONZE_ROOT, silver_root: Path = SILVER_ROOT, funding_root: Path = FUNDING_ROOT,
    labels_root: Path = LABELS_ROOT, run_id: str | None = None, block_bootstrap_resamples: int = 500,
    progress_cb=None,
) -> BacktestBuildResult:
    def report_stage(stage: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, 0, None)

    resolved_costs, cost_provenance = resolve_cost_scenarios(costs_config, cost_scenario_values)

    # Identity-relevant lookups that must happen BEFORE the cache check (same pattern as
    # every other builder in this project: gather everything that defines content first,
    # then compute artifact_id, then check reuse) - a cheap JSON-only peek at the CNN-GRU
    # report and fold definition, plus a funding-coverage query, so that newly-ingested
    # funding data changes the artifact_id instead of silently reusing a stale report.
    report_stage("resolving_identity")
    cnn_gru_report_peek = peek_cnn_gru_report(symbol, cnn_gru_artifact_id, reports_root=reports_root)
    fold_artifact_id = cnn_gru_report_peek["fold_artifact_id"]
    fold_dir = _fold_artifact_dir(datasets_root, symbol, fold_artifact_id)
    fold_definition = json.loads((fold_dir / FOLD_DEFINITION_FILENAME).read_text())
    fold_window = fold_definition["fold_window"]
    funding_table = load_funding_rates_covering(
        symbol, fold_window["outer_evaluation_start_ms"], fold_window["outer_evaluation_end_ms"],
        funding_root=funding_root)
    funding_fingerprint = compute_funding_fingerprint(funding_table)

    artifact_id = compute_backtest_artifact_id(cnn_gru_artifact_id, variant, seed, resolved_costs,
                                                latency_scenarios_ms, funding_fingerprint, code_version)
    final_dir = backtest_artifact_dir(reports_root, symbol, artifact_id)
    if ensure_valid_bundle_or_quarantine(final_dir, artifact_id):
        return BacktestBuildResult(symbol=symbol, artifact_id=artifact_id,
                                    cnn_gru_artifact_id=cnn_gru_artifact_id, variant=variant,
                                    seed=seed, report_path=str(final_dir / BACKTEST_REPORT_FILENAME),
                                    reused_existing=True)

    report_stage("loading_checkpoint")
    loaded = load_cnn_gru_checkpoint(symbol, cnn_gru_artifact_id, variant, seed,
                                      reports_root=reports_root)
    cnn_gru_report = loaded.report
    feature_artifact_id = cnn_gru_report["feature_artifact_id"]
    sequence_length = cnn_gru_report["sequence_length"]
    class_order = cnn_gru_report["class_order"]
    reject_flag = cnn_gru_report["reject_sequences_with_invalid_candles"]
    temperature = TemperatureCalibration(temperature=loaded.run["temperature"])
    idx_up, idx_down, idx_neutral = class_order.index("UP"), class_order.index("DOWN"), class_order.index("NEUTRAL")

    report_stage("assembling_dataset")
    assembled = assemble_sequence_dataset(
        symbol, fold_artifact_id, feature_artifact_id, class_order, sequence_length,
        reject_sequences_with_invalid_candles=reject_flag,
        datasets_root=datasets_root, features_root=features_root,
    )
    inner = assembled.segments[SEGMENT_INNER]
    outer = assembled.segments[SEGMENT_OUTER]
    if outer.n == 0:
        raise InsufficientOuterDataError(
            "outer_evaluation has zero assembled sequences - cannot backtest this fold"
        )

    report_stage("scoring_model")
    device = select_device()
    inner_logits = predict_logits(loaded.model, inner.scalar_scaled, inner.footprint, device=device)
    outer_logits = predict_logits(loaded.model, outer.scalar_scaled, outer.footprint, device=device)
    inner_proba = apply_temperature(inner_logits, temperature)
    outer_proba = apply_temperature(outer_logits, temperature)

    label_artifact_id = fold_definition["label_artifact_id"]
    label_dir = label_artifact_dir(labels_root, symbol, label_artifact_id)
    label_config_json = json.loads((label_dir / LABEL_CONFIG_FILENAME).read_text())
    label_config_dict = label_config_json["label_config"]

    # Inner U_t/L_t and neutral-return estimates: frozen target-definition properties, from
    # the label artifact's own stored fields (25.2) - never re-derived per scenario.
    inner_u_bps, inner_l_bps = compute_barrier_distances_bps(
        inner.entry_reference_price, inner.upper_price, inner.lower_price)
    outer_u_bps, outer_l_bps = compute_barrier_distances_bps(
        outer.entry_reference_price, outer.upper_price, outer.lower_price)

    # 27.3 stability-breakdown context, aligned to the full outer array (sliced down to
    # whichever rows actually traded, per scenario, inside build_scenario_report): the
    # decision candle's own volatility/volume regime and barrier size are frozen properties
    # of the label/feature artifacts (not scenario-dependent); confidence depends only on the
    # calibrated probabilities (also not latency/cost-scenario-dependent).
    volume_idx = SCALAR_FEATURE_NAMES.index("volume_surprise")
    volatility_idx = SCALAR_FEATURE_NAMES.index("volatility_ratio_short_long")
    outer_volume_regime = bucket_by_quantile(outer.scalar_scaled[:, -1, volume_idx])
    outer_volatility_regime = bucket_by_quantile(outer.scalar_scaled[:, -1, volatility_idx])
    outer_barrier_bucket = bucket_by_quantile((outer_u_bps + outer_l_bps) / 2.0)
    outer_confidence = outer_proba.max(axis=1)
    outer_confidence_bucket = bucket_by_quantile(outer_confidence)

    report_stage("loading_outer_trades")
    trade_time_ms, trade_id, trade_price, coverage_end_ms = load_trades_for_range(
        symbol, fold_window["outer_evaluation_start_ms"], fold_window["outer_evaluation_end_ms"],
        max(latency_scenarios_ms), label_config_dict,
        bronze_root=bronze_root, candles_root=candles_root, silver_root=silver_root,
    )
    candles = load_candles_for_range(symbol, fold_window["fit_start_ms"],
                                      fold_window["outer_evaluation_end_ms"], candles_root)
    sigma_full = compute_sigma_label(candles, label_config_dict["label_volatility_half_life"])
    grid_start = int(candles.column("candle_start_ms")[0].as_py())
    outer_grid_idx = (outer.candle_start_ms - grid_start) // DEFAULT_INTERVAL_MS
    sigma_outer = sigma_full[outer_grid_idx]

    label_valid_inner = np.ones(inner.n, dtype=bool)  # assembled segments are already sample_valid-filtered

    scenarios_report: dict[str, dict] = {}
    for cost_scenario_name, cost_values in resolved_costs.items():
        report_stage(f"policy_fit_{cost_scenario_name}")
        policy = fit_ev_policy(
            inner_proba[:, idx_up], inner_proba[:, idx_down], inner_proba[:, idx_neutral],
            label_valid_inner, inner.label, inner.entry_reference_price, inner.upper_price,
            inner.lower_price, inner.max_favorable_excursion_bps, inner.max_adverse_excursion_bps,
            inner.return_at_time_barrier_bps, inner.entry_reference_time_ms,
            inner.label_end_time_ms, cost_values, funding_table,
        )

        # 25.2: EV on outer_evaluation reuses the SAME neutral-return estimates fit on
        # inner_calibration (a frozen target-definition statistic, not refit per scenario) -
        # only minimum_ev_bps (also fit on inner) and the outer probabilities/barriers vary.
        neutral_for_outer = NeutralReturnEstimates(
            neutral_long_return_bps=policy.neutral_long_return_bps,
            neutral_short_return_bps=policy.neutral_short_return_bps,
            n_neutral_samples=policy.n_neutral_samples,
        )
        outer_ev_long, outer_ev_short = compute_ev_bps(
            outer_proba[:, idx_up], outer_proba[:, idx_down], outer_proba[:, idx_neutral],
            outer_u_bps, outer_l_bps, neutral_for_outer, policy.round_trip_cost_bps,
        )
        directions = decide_directions(outer_ev_long, outer_ev_short, policy.minimum_ev_bps)
        signal_mask = np.array([d != DIRECTION_NONE for d in directions])

        latency_reports: dict[str, dict] = {}
        for latency_ms in latency_scenarios_ms:
            report_stage(f"execute_{cost_scenario_name}_{latency_ms}ms")
            scenario_label_config = LabelConfig(**{**label_config_dict, "entry_latency_ms": latency_ms})

            sig_idx = np.flatnonzero(signal_mask)
            if len(sig_idx) == 0:
                trade_result = None
            else:
                trade_result = simulate_trades(
                    outer.candle_start_ms[sig_idx], outer.decision_time_ms[sig_idx],
                    [directions[i] for i in sig_idx], sigma_outer[sig_idx],
                    trade_time_ms, trade_id, trade_price, scenario_label_config, coverage_end_ms,
                    cost_values, funding_table,
                )

            latency_reports[str(latency_ms)] = build_scenario_report(
                trade_result, fold_window["outer_evaluation_start_ms"],
                fold_window["outer_evaluation_end_ms"], cost_scenario_name,
                cost_provenance[cost_scenario_name], funding_table is not None,
                block_bootstrap_resamples, sig_idx=sig_idx,
                volume_regime_all=outer_volume_regime, volatility_regime_all=outer_volatility_regime,
                barrier_bucket_all=outer_barrier_bucket, confidence_bucket_all=outer_confidence_bucket,
            )
        scenarios_report[cost_scenario_name] = {
            "cost_values": cost_values, "cost_provenance": cost_provenance[cost_scenario_name],
            "policy": asdict(policy), "latency_scenarios": latency_reports,
        }

    report_dict = {
        "symbol": symbol, "artifact_id": artifact_id, "cnn_gru_artifact_id": cnn_gru_artifact_id,
        "variant": variant, "seed": seed, "fold_artifact_id": fold_artifact_id,
        "feature_artifact_id": feature_artifact_id, "label_artifact_id": label_artifact_id,
        "code_version": code_version, "latency_scenarios_ms": latency_scenarios_ms,
        "temperature": temperature.temperature,
        "funding_data_available": funding_table is not None and funding_table.num_rows > 0,
        "scenarios": scenarios_report,
    }

    symbol_dir = reports_root / "backtests" / f"symbol={symbol}"
    clear_orphan_staging(symbol_dir, artifact_id)
    staging = staging_dir_for(symbol_dir, artifact_id, run_id)
    staging.mkdir(parents=True)
    (staging / BACKTEST_REPORT_FILENAME).write_text(json.dumps(report_dict, indent=2, sort_keys=True, default=str))

    _validate_backtest_staging(staging, artifact_id, set(resolved_costs), set(str(x) for x in latency_scenarios_ms))

    bundle_manifest = {
        "artifact_id": artifact_id,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": {BACKTEST_REPORT_FILENAME: file_sha256(str(staging / BACKTEST_REPORT_FILENAME))},
    }
    (staging / ARTIFACT_MANIFEST_FILENAME).write_text(json.dumps(bundle_manifest, indent=2, sort_keys=True))
    publish_atomically(staging, final_dir)

    return BacktestBuildResult(symbol=symbol, artifact_id=artifact_id,
                                cnn_gru_artifact_id=cnn_gru_artifact_id, variant=variant, seed=seed,
                                report_path=str(final_dir / BACKTEST_REPORT_FILENAME), reused_existing=False)


def build_scenario_report(trade_result, range_start_ms: int, range_end_ms: int,
                           cost_scenario_name: str, cost_provenance_name: str,
                           funding_data_available: bool, block_bootstrap_resamples: int, *,
                           sig_idx: np.ndarray, volume_regime_all: np.ndarray,
                           volatility_regime_all: np.ndarray, barrier_bucket_all: np.ndarray,
                           confidence_bucket_all: np.ndarray) -> dict:
    """Per-scenario economic metrics/equity/drawdown/stability/bootstrap/cost-provenance report
    for whichever [range_start_ms, range_end_ms) window trade_result was executed over - shared
    by run_backtest (outer_evaluation, per dev fold) and src.final_test.final_test_runner
    (HOLDOUT, exactly once)."""
    if trade_result is None:
        executed_mask = np.zeros(0, dtype=bool)
    else:
        executed_mask = trade_result.executable

    if trade_result is None or not executed_mask.any():
        net_bps = np.zeros(0)
        direction = []
        holding = np.zeros(0)
        entry_time = np.zeros(0, dtype=np.int64)
        exit_time = np.zeros(0, dtype=np.int64)
        decision_time = np.zeros(0, dtype=np.int64)
        funding_provenance = []
        outer_row_idx = np.zeros(0, dtype=np.int64)
    else:
        order = np.argsort(trade_result.entry_time_ms[executed_mask])
        keep = enforce_one_position_at_a_time(
            order, trade_result.entry_time_ms[executed_mask], trade_result.exit_time_ms[executed_mask])
        sel = np.flatnonzero(executed_mask)[keep]
        net_bps = trade_result.net_bps[sel]
        direction = [trade_result.direction[i] for i in sel]
        holding = trade_result.holding_time_ms[sel]
        entry_time = trade_result.entry_time_ms[sel]
        exit_time = trade_result.exit_time_ms[sel]
        decision_time = trade_result.decision_time_ms[sel]
        funding_provenance = [trade_result.funding_provenance[i] for i in sel]
        outer_row_idx = sig_idx[sel]  # map back to the full outer array for regime context

    econ = compute_economic_metrics(net_bps, direction, holding, entry_time, range_start_ms, range_end_ms)
    equity_curve = compute_equity_curve(net_bps).tolist()
    drawdown_curve = compute_drawdown_bps(compute_equity_curve(net_bps)).tolist()

    stability: dict[str, dict] = {}
    if len(net_bps) > 0:
        direction_arr = np.array(direction)
        stability["long_vs_short"] = breakdown_by(net_bps, direction, holding, entry_time,
                                                    direction_arr, range_start_ms, range_end_ms)
        stability["calendar_year"] = breakdown_by(net_bps, direction, holding, entry_time,
                                                   calendar_year(entry_time), range_start_ms, range_end_ms)
        stability["calendar_quarter"] = breakdown_by(net_bps, direction, holding, entry_time,
                                                      calendar_quarter(entry_time), range_start_ms, range_end_ms)
        stability["time_of_day"] = breakdown_by(net_bps, direction, holding, entry_time,
                                                 hour_of_day(entry_time), range_start_ms, range_end_ms)
        stability["volatility_regime"] = breakdown_by(
            net_bps, direction, holding, entry_time, volatility_regime_all[outer_row_idx],
            range_start_ms, range_end_ms)
        stability["volume_regime"] = breakdown_by(
            net_bps, direction, holding, entry_time, volume_regime_all[outer_row_idx],
            range_start_ms, range_end_ms)
        stability["barrier_size_bucket"] = breakdown_by(
            net_bps, direction, holding, entry_time, barrier_bucket_all[outer_row_idx],
            range_start_ms, range_end_ms)
        stability["prediction_confidence_bucket"] = breakdown_by(
            net_bps, direction, holding, entry_time, confidence_bucket_all[outer_row_idx],
            range_start_ms, range_end_ms)

    bootstrap = block_bootstrap_cis(net_bps, n_resamples=block_bootstrap_resamples)

    funding_provenance_counts: dict[str, int] = {}
    for p in funding_provenance:
        funding_provenance_counts[p] = funding_provenance_counts.get(p, 0) + 1

    # FR-F: "never silently blend observed vs. assumed" - the scenario-level tag must reflect
    # the ACTUAL per-trade mix, not just whether any funding data exists at all. A scenario
    # where most trades used real rates but a handful fell back to the allowance (e.g. a
    # holding period straddling the edge of ingested coverage) is "mixed", not blanket
    # "historically_observed" - collapsing that distinction is exactly the silent blending
    # FR-F prohibits, even though the per-trade ledger and funding_provenance_by_trade_counts
    # already carry the honest breakdown.
    # "no_funding_crossing" trades made no funding decision at all (zero cost either way) and
    # are excluded from the observed-vs-allowance determination - only trades that actually
    # crossed a funding boundary count as evidence of which provenance applies.
    decisive_provenances = {p for p in funding_provenance_counts if p != "no_funding_crossing"}
    if not decisive_provenances:
        funding_tag = "historically_observed" if funding_data_available else "configured_conservative_allowance"
    elif decisive_provenances == {"historically_observed"}:
        funding_tag = "historically_observed"
    elif decisive_provenances == {"configured_conservative_allowance"}:
        funding_tag = "configured_conservative_allowance"
    else:
        funding_tag = "mixed_historically_observed_and_configured_allowance"

    return {
        "n_trades": int(len(net_bps)),
        "economic_metrics": econ.to_dict(),
        "equity_curve": equity_curve,
        "drawdown_curve_bps": drawdown_curve,
        "stability_breakdowns": stability,
        "bootstrap_cis": {k: asdict(v) for k, v in bootstrap.items()},
        "cost_provenance": {
            "fees": "configured_assumption",
            "spread": "configured_assumption",
            "market_impact": "configured_assumption",
            "latency": "configured_assumption",
            "funding": funding_tag,
        },
        "funding_provenance_by_trade_counts": funding_provenance_counts,
        "trade_ledger": [
            {"decision_time_ms": int(decision_time[i]), "direction": direction[i],
             "entry_time_ms": int(entry_time[i]), "exit_time_ms": int(exit_time[i]),
             "net_bps": float(net_bps[i]), "holding_time_ms": int(holding[i]),
             "funding_provenance": funding_provenance[i]}
            for i in range(len(net_bps))
        ],
    }


def _validate_backtest_staging(staging: Path, artifact_id: str, expected_cost_scenarios: set,
                                expected_latency_scenarios: set) -> None:
    try:
        report = json.loads((staging / BACKTEST_REPORT_FILENAME).read_text())
    except Exception as exc:  # noqa: BLE001
        raise BacktestArtifactValidationError(f"staged backtest report failed to reload: {exc}") from exc
    if report.get("artifact_id") != artifact_id:
        raise BacktestArtifactValidationError("backtest_report.json artifact_id mismatch")
    scenarios = report.get("scenarios", {})
    if set(scenarios.keys()) != expected_cost_scenarios:
        raise BacktestArtifactValidationError(
            f"expected cost scenarios {expected_cost_scenarios}, found {set(scenarios.keys())}"
        )
    for cost_name, cost_report in scenarios.items():
        latency_keys = set(cost_report.get("latency_scenarios", {}).keys())
        if latency_keys != expected_latency_scenarios:
            raise BacktestArtifactValidationError(
                f"cost scenario {cost_name!r}: expected latency scenarios "
                f"{expected_latency_scenarios}, found {latency_keys}"
            )
        for latency_name, scenario_report in cost_report["latency_scenarios"].items():
            provenance = scenario_report.get("cost_provenance", {})
            if provenance.get("funding") not in ("historically_observed", "configured_conservative_allowance",
                                                  "mixed_historically_observed_and_configured_allowance"):
                raise BacktestArtifactValidationError(
                    f"{cost_name}/{latency_name}: funding provenance must be explicit, got "
                    f"{provenance.get('funding')!r}"
                )


def list_backtest_reports(reports_root: Path = REPORTS_ROOT) -> list[dict]:
    from src.common.artifacts import STAGING_PREFIX, verify_bundle

    reports = []
    backtests_root = reports_root / "backtests"
    if not backtests_root.exists():
        return reports
    for report_path in backtests_root.rglob(BACKTEST_REPORT_FILENAME):
        if STAGING_PREFIX in str(report_path):
            continue
        artifact_dir_path = report_path.parent
        artifact_id = artifact_dir_path.name.split("=", 1)[-1]
        if not verify_bundle(artifact_dir_path, artifact_id):
            continue
        reports.append(json.loads(report_path.read_text()))
    return reports
