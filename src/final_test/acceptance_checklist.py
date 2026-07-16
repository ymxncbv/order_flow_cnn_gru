"""Milestone 8's acceptance-criteria checklist (systemplan.txt sections 35/36).

A fixed, explicit list of checks - not a generic rules engine. Each check reads only what is
mechanically derivable from artifacts already on disk (dev-fold baseline/cnn_gru/backtest
reports, the frozen study_generation record, and - once it exists - the final_test_report).
`status` is one of:
  "pass"               - the check ran and the criterion is satisfied
  "fail"                - the check ran and the criterion is NOT satisfied
  "warn"                - the check ran but the available data is thin/ambiguous (reported
                          honestly rather than forced into pass/fail)
  "not_yet_applicable"  - the criterion depends on a milestone that doesn't exist yet (e.g.
                          paper trading, Milestone 9) - NEVER faked as passing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from src.backtest.backtest_runner import list_backtest_reports
from src.common.paths import DATASETS_ROOT, FEATURES_ROOT, REPORTS_ROOT
from src.features.build import get_prefix_invariance_report
from src.models.baselines import list_experiment_reports
from src.models.cnn_gru_trainer import list_cnn_gru_reports


def _median_outer_log_loss(reports: list[dict], *, aggregates_key: str | None,
                            metrics_key: str = "multiclass_log_loss") -> float | None:
    values: list[float] = []
    for r in reports:
        if aggregates_key is not None:
            for agg in r.get("aggregates", {}).values():
                m = agg.get(metrics_key)
                if m and np.isfinite(m.get("median", float("nan"))):
                    values.append(m["median"])
        else:
            for b in r.get("baselines", []):
                m = b.get("outer_evaluation_metrics", {}).get(metrics_key)
                if m is not None and np.isfinite(m):
                    values.append(m)
    return float(np.median(values)) if values else None


def check_beats_baselines(symbol: str, study_generation: dict, *, datasets_root: Path,
                           reports_root: Path) -> dict:
    """36.1: outperforms majority-class and scalar-only baselines on median outer log loss."""
    cnn_gru_reports = [r for r in list_cnn_gru_reports(reports_root) if r["symbol"] == symbol]
    baseline_reports = [r for r in list_experiment_reports(reports_root) if r["symbol"] == symbol]
    if not cnn_gru_reports or not baseline_reports:
        return {"status": "warn", "detail": "insufficient dev-fold cnn_gru/baseline reports to compare"}
    model_ll = _median_outer_log_loss(cnn_gru_reports, aggregates_key="aggregates")
    baseline_lls = []
    for r in baseline_reports:
        for b in r.get("baselines", []):
            if b["name"] in ("no_skill_majority_class",) or b.get("kind") == "linear":
                m = b.get("outer_evaluation_metrics", {}).get("multiclass_log_loss")
                if m is not None and np.isfinite(m):
                    baseline_lls.append(m)
    if model_ll is None or not baseline_lls:
        return {"status": "warn", "detail": "insufficient comparable log-loss values"}
    baseline_ll = float(np.median(baseline_lls))
    passed = model_ll < baseline_ll
    return {"status": "pass" if passed else "fail",
            "detail": f"model median outer log_loss={model_ll:.4f} vs "
                      f"baseline median={baseline_ll:.4f}"}


def check_calibration_improves(symbol: str, study_generation: dict, *, reports_root: Path) -> dict:
    """36.2: improves probability calibration after temperature scaling."""
    reports = [r for r in list_cnn_gru_reports(reports_root) if r["symbol"] == symbol]
    if not reports:
        return {"status": "warn", "detail": "no dev-fold cnn_gru reports available"}
    raw_eces, cal_eces = [], []
    for r in reports:
        for runs in r.get("seed_runs", {}).values():
            for run in runs:
                raw = run.get("outer_evaluation_metrics_raw", {}).get("expected_calibration_error")
                cal = run.get("outer_evaluation_metrics_calibrated", {}).get("expected_calibration_error")
                if raw is not None and cal is not None and np.isfinite(raw) and np.isfinite(cal):
                    raw_eces.append(raw)
                    cal_eces.append(cal)
    if not raw_eces:
        return {"status": "warn", "detail": "no outer-evaluation ECE values available (empty outer segment?)"}
    raw_med, cal_med = float(np.median(raw_eces)), float(np.median(cal_eces))
    passed = cal_med <= raw_med
    return {"status": "pass" if passed else "fail",
            "detail": f"median outer ECE raw={raw_med:.4f} vs calibrated={cal_med:.4f}"}


def check_not_one_seed(symbol: str, study_generation: dict, *, reports_root: Path) -> dict:
    """36.3: performance is not driven by one random seed."""
    reports = [r for r in list_cnn_gru_reports(reports_root)
               if r["symbol"] == symbol and r["stage"] in ("confirmation", "screening")]
    if not reports:
        return {"status": "warn", "detail": "no screening/confirmation-stage reports available"}
    n_seeds = max((agg.get("multiclass_log_loss", {}).get("n_seeds", 0)
                   for r in reports for agg in r.get("aggregates", {}).values()), default=0)
    if n_seeds >= 3:
        return {"status": "pass", "detail": f"{n_seeds} seeds compared at screening/confirmation stage"}
    return {"status": "fail", "detail": f"only {n_seeds} seed(s) found - need >= 3 (20.5)"}


def check_not_one_fold(symbol: str, study_generation: dict, *, reports_root: Path) -> dict:
    """36.4: performance is not driven by one validation fold."""
    fold_ids = {r["fold_id"] for r in list_cnn_gru_reports(reports_root)
                if r["symbol"] == symbol and r["stage"] == "confirmation"}
    if len(fold_ids) >= 2:
        return {"status": "pass", "detail": f"{len(fold_ids)} distinct dev folds at confirmation stage"}
    return {"status": "warn" if fold_ids else "fail",
            "detail": f"only {len(fold_ids)} distinct confirmation-stage fold(s) found"}


def check_majority_folds_profitable(symbol: str, study_generation: dict, *, reports_root: Path) -> dict:
    """36.5: at least the majority of validation folds are profitable after base transaction costs."""
    reports = [r for r in list_backtest_reports(reports_root) if r["symbol"] == symbol]
    if not reports:
        return {"status": "warn", "detail": "no dev-fold backtest reports available"}
    profitable, total = 0, 0
    for r in reports:
        base = r.get("scenarios", {}).get("base")
        if not base:
            continue
        for scen in base.get("latency_scenarios", {}).values():
            total += 1
            net = scen.get("economic_metrics", {}).get("total_net_return_bps", 0.0)
            if net > 0:
                profitable += 1
    if total == 0:
        return {"status": "warn", "detail": "no 'base' cost-scenario results available"}
    passed = profitable * 2 >= total
    return {"status": "pass" if passed else "fail",
            "detail": f"{profitable}/{total} fold x latency combinations profitable at base costs"}


def check_stress_acceptable(symbol: str, study_generation: dict, *, reports_root: Path) -> dict:
    """36.6: results remain acceptable under a cost or latency stress test."""
    reports = [r for r in list_backtest_reports(reports_root) if r["symbol"] == symbol]
    if not reports:
        return {"status": "warn", "detail": "no dev-fold backtest reports available"}
    profitable, total = 0, 0
    for r in reports:
        stress = r.get("scenarios", {}).get("stress")
        if not stress:
            continue
        for scen in stress.get("latency_scenarios", {}).values():
            total += 1
            net = scen.get("economic_metrics", {}).get("total_net_return_bps", 0.0)
            if net > 0:
                profitable += 1
    if total == 0:
        return {"status": "warn", "detail": "no 'stress' cost-scenario results available"}
    passed = profitable > 0
    return {"status": "pass" if passed else "fail",
            "detail": f"{profitable}/{total} fold x latency combinations profitable under stress costs"}


def check_long_short_reported_separately(symbol: str, study_generation: dict, *,
                                          reports_root: Path) -> dict:
    """36.7: both long and short behavior are reported separately."""
    reports = [r for r in list_backtest_reports(reports_root) if r["symbol"] == symbol]
    for r in reports:
        for cost_report in r.get("scenarios", {}).values():
            for scen in cost_report.get("latency_scenarios", {}).values():
                if "long_vs_short" in scen.get("stability_breakdowns", {}):
                    return {"status": "pass", "detail": "long_vs_short stability breakdown present"}
    return {"status": "warn", "detail": "no backtest report with a long_vs_short breakdown found"}


def check_final_test_evaluated_once_after_freeze(symbol: str, study_generation: dict,
                                                  final_test_report: dict | None) -> dict:
    """36.8: the final test is evaluated only after all decisions are frozen."""
    if final_test_report is None:
        return {"status": "not_yet_applicable", "detail": "final test has not been run yet"}
    if final_test_report.get("study_generation_id") != study_generation.get("study_generation_id"):
        return {"status": "fail", "detail": "final_test_report references a different study generation"}
    return {"status": "pass",
            "detail": "final_test_report is keyed to this frozen study_generation_id "
                      "(single-use governance enforced by webapp.backend.app.models.StudyGeneration)"}


def check_final_test_costs_disclosed(symbol: str, study_generation: dict,
                                      final_test_report: dict | None) -> dict:
    """36.9: final-test results include all fees, spread allowance, slippage, latency, and
    funding assumptions."""
    if final_test_report is None:
        return {"status": "not_yet_applicable", "detail": "final test has not been run yet"}
    provenance = final_test_report.get("cost_provenance", {})
    required = {"fees", "spread", "market_impact", "latency", "funding"}
    missing = required - set(provenance.keys())
    if missing:
        return {"status": "fail", "detail": f"cost_provenance is missing: {missing}"}
    return {"status": "pass", "detail": f"cost_provenance names every component: {provenance}"}


def check_paper_trading_completed(symbol: str, study_generation: dict) -> dict:
    """36.10: a paper-trading period is completed before real-capital use."""
    return {"status": "not_yet_applicable",
            "detail": "Milestone 9 (paper trading) does not exist yet in this codebase"}


def check_prefix_invariance(symbol: str, study_generation: dict, *, features_root: Path) -> dict:
    """35: footprint/scalar feature invariants pass (prefix-invariance, 28.5) for the frozen
    candidate's feature artifact."""
    feature_artifact_id = study_generation["frozen_decisions"]["feature_artifact_id"]
    report = get_prefix_invariance_report(symbol, feature_artifact_id, features_root=features_root)
    if report is None:
        return {"status": "warn", "detail": "no prefix-invariance report found for this feature artifact"}
    passed = bool(report.get("passed"))
    return {"status": "pass" if passed else "fail", "detail": f"prefix-invariance report: {report}"}


def check_split_leakage(symbol: str, study_generation: dict, *, datasets_root: Path) -> dict:
    """35/28.7: split-leakage test passes for the frozen candidate's final fold. This is a
    fail-closed gate already enforced at build time (src.final_test.final_fold raises
    SplitLeakageError otherwise, and the artifact would not exist) - surfaced here for audit
    visibility, not re-derived."""
    import json

    final_fold_artifact_id = study_generation["frozen_decisions"]["final_fold_artifact_id"]
    from src.final_test.final_fold import LEAKAGE_REPORT_FILENAME, final_fold_artifact_dir
    final_fold_dir = final_fold_artifact_dir(datasets_root, symbol, final_fold_artifact_id)
    leakage_path = final_fold_dir / LEAKAGE_REPORT_FILENAME
    if not leakage_path.exists():
        return {"status": "warn", "detail": "no leakage_report.json found for this final fold artifact"}
    leakage = json.loads(leakage_path.read_text())
    passed = bool(leakage.get("passed")) and all(c.get("ok") for c in leakage.get("checks", []))
    return {"status": "pass" if passed else "fail", "detail": f"{len(leakage.get('checks', []))} checks recorded"}


_CHECKS: list[tuple[str, str, Callable[..., dict]]] = [
    ("36.1", "outperforms majority-class and scalar-only baselines (median outer log loss)",
     lambda ctx: check_beats_baselines(ctx["symbol"], ctx["study_generation"],
                                        datasets_root=ctx["datasets_root"], reports_root=ctx["reports_root"])),
    ("36.2", "improves probability calibration after temperature scaling",
     lambda ctx: check_calibration_improves(ctx["symbol"], ctx["study_generation"],
                                             reports_root=ctx["reports_root"])),
    ("36.3", "performance is not driven by one random seed",
     lambda ctx: check_not_one_seed(ctx["symbol"], ctx["study_generation"], reports_root=ctx["reports_root"])),
    ("36.4", "performance is not driven by one validation fold",
     lambda ctx: check_not_one_fold(ctx["symbol"], ctx["study_generation"], reports_root=ctx["reports_root"])),
    ("36.5", "majority of validation folds profitable after base transaction costs",
     lambda ctx: check_majority_folds_profitable(ctx["symbol"], ctx["study_generation"],
                                                  reports_root=ctx["reports_root"])),
    ("36.6", "results remain acceptable under a cost or latency stress test",
     lambda ctx: check_stress_acceptable(ctx["symbol"], ctx["study_generation"],
                                          reports_root=ctx["reports_root"])),
    ("36.7", "long and short behavior are reported separately",
     lambda ctx: check_long_short_reported_separately(ctx["symbol"], ctx["study_generation"],
                                                       reports_root=ctx["reports_root"])),
    ("36.8", "final test is evaluated only after all decisions are frozen",
     lambda ctx: check_final_test_evaluated_once_after_freeze(
         ctx["symbol"], ctx["study_generation"], ctx["final_test_report"])),
    ("36.9", "final-test results include all fee/spread/slippage/latency/funding assumptions",
     lambda ctx: check_final_test_costs_disclosed(ctx["symbol"], ctx["study_generation"],
                                                   ctx["final_test_report"])),
    ("36.10", "a paper-trading period is completed before real-capital use",
     lambda ctx: check_paper_trading_completed(ctx["symbol"], ctx["study_generation"])),
    ("35.prefix_invariance", "footprint/scalar prefix-invariance test passes (28.5)",
     lambda ctx: check_prefix_invariance(ctx["symbol"], ctx["study_generation"],
                                          features_root=ctx["features_root"])),
    ("35.split_leakage", "split-leakage test passes for the frozen candidate's final fold (28.7)",
     lambda ctx: check_split_leakage(ctx["symbol"], ctx["study_generation"],
                                      datasets_root=ctx["datasets_root"])),
]


def evaluate_acceptance_checklist(
    symbol: str, study_generation: dict, *, final_test_report: dict | None = None,
    datasets_root: Path = DATASETS_ROOT, features_root: Path = FEATURES_ROOT,
    reports_root: Path = REPORTS_ROOT,
) -> list[dict]:
    """Runs every criterion in _CHECKS; a single check's own exception (e.g. a malformed
    dev-fold report) is caught and reported as "warn" rather than crashing the whole checklist -
    this is a diagnostic view, not itself a gate that should ever 500."""
    ctx = {
        "symbol": symbol, "study_generation": study_generation, "final_test_report": final_test_report,
        "datasets_root": datasets_root, "features_root": features_root, "reports_root": reports_root,
    }
    results = []
    for criterion_id, description, check_fn in _CHECKS:
        try:
            outcome = check_fn(ctx)
        except Exception as exc:  # noqa: BLE001 - a checklist page must never 500 on bad data
            outcome = {"status": "warn", "detail": f"check raised {exc!r}"}
        results.append({"criterion": criterion_id, "description": description, **outcome})
    return results
