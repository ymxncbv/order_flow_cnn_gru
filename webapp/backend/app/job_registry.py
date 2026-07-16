"""Static registry of known job types -> resource class (FR-C).

Pipeline milestones (1-9) register their real job types here as they're implemented;
Milestone 0 only needs "dummy_job" to prove the orchestration mechanics end-to-end.
"""
from __future__ import annotations

JOB_TYPE_RESOURCE_CLASS: dict[str, str] = {
    "dummy_job": "CPU",
    "ingest_month": "IO",
    "build_candles": "CPU",
    "rebuild_enrichment_cache": "CPU",
    "build_fold_features": "CPU",
    "check_prefix_invariance": "CPU",
    "build_labels": "CPU",
    "build_purged_folds": "CPU",
    "run_baselines": "CPU",
    # GPU concurrency limit 1 (FR-C); this environment has no GPU, so it runs on CPU, but the
    # resource class is GPU because that's what a real deployment must gate to 1 concurrent run.
    "run_cnn_gru": "GPU",
    "ingest_funding": "IO",
    "run_backtest": "CPU",
    # Milestone 8: build_final_fold/build_final_fold_features mirror build_purged_folds/
    # build_fold_features's existing resource classes exactly. Training the frozen_candidate
    # checkpoint reuses the EXISTING "run_cnn_gru" job type unchanged - run_cnn_gru_experiment
    # already generically accepts stage="frozen_candidate" against these new artifact ids, no
    # new training job type needed.
    "build_final_fold": "CPU",
    "build_final_fold_features": "CPU",
    "run_final_test": "GPU",
    # Milestone 9: the live collector is a long-running, always-on job - "LIVE" (concurrency 1)
    # was reserved from Milestone 0 for exactly this, unused until now.
    "run_paper_trading": "LIVE",
    # Post-Milestone-9 follow-up: model-interpretability tooling (ablation/PDP) is
    # inference-only against an already-trained checkpoint - CPU-classed, not GPU, since it
    # does no training and shares no resource contention with run_cnn_gru.
    "run_interpretability": "CPU",
}

# FR-C: job identity includes the code version of the task's semantics. Bump a job type's
# entry whenever its output semantics change, or an identical resubmission will dedup against
# a stale SUCCEEDED job built with the old code (observed in practice: the Milestone 4 v2
# label-boundary fix was silently skipped until code version entered the idempotency key).
# This is also the single source the task functions pass down to the artifact builders, so
# artifact ids and job identity can never disagree about the code version.
JOB_TYPE_CODE_VERSION: dict[str, str] = {
    "dummy_job": "v1",
    "ingest_month": "v1",
    "build_candles": "v1",
    "rebuild_enrichment_cache": "v1",
    "build_fold_features": "v1",
    "check_prefix_invariance": "v1",
    "build_labels": "v2",         # v2: exclusive coverage-end fix + MFE/MAE clamp (M4 review)
    "build_purged_folds": "v2",   # v2: shared warm-up, holdout redaction, bundle validation
    # v3: FootprintCNNEncoder's per-layer GroupNorm group counts corrected (4/8/8, not a
    # uniform 4) while implementing Milestone 6 against the actual systemplan.txt 19.2 spec -
    # this changes one_candle_cnn's real computation, not just its identity.
    "run_baselines": "v3",
    # v2: artifact identity now includes reject_sequences_with_invalid_candles (M6 review,
    # blocking fix 2); real device selection + mixed-precision handling + batched inference
    # (blocking fix 1); enforced seed counts per stage (blocking fix 3); temperature-fit
    # convergence/finiteness validation (blocking fix 4).
    "run_cnn_gru": "v2",
    "ingest_funding": "v1",
    # v3: v2 added a funding-data fingerprint to artifact identity; v3 fixes the scenario-
    # level funding provenance tag to reflect the ACTUAL per-trade mix (observed/allowance/
    # mixed/no-crossing) instead of collapsing to "historically observed" whenever any
    # funding data exists at all - both found and fixed during the real-data verification pass.
    # v4: fit_ev_policy's inner-calibration threshold search now enforces the same 24.1
    # one-position-at-a-time chronological admission rule outer-evaluation already used, via a
    # shared execution_simulator.enforce_one_position_at_a_time function - previously the
    # threshold was scored by summing every candidate signal's return independently, an
    # infeasible objective that could diverge from what outer-evaluation/live execution can
    # actually admit (external review finding).
    "run_backtest": "v4",
    # Milestone 8's frozen_candidate stage reuses run_cnn_gru_experiment unchanged behind a new
    # stage value (already part of compute_cnn_gru_artifact_id's hash inputs, so it can never
    # collide with an existing dev-fold artifact) - the outer.n==0 accommodation only ever
    # triggers for that new stage (dev-fold stages already enforced outer.n>0, so their behavior
    # is bit-for-bit unchanged) - no code_version bump needed for "run_cnn_gru" itself.
    "build_final_fold": "v1",
    "build_final_fold_features": "v1",
    "run_final_test": "v1",
    "run_paper_trading": "v1",
    "run_interpretability": "v1",
}


def resource_class_for(job_type: str) -> str:
    try:
        return JOB_TYPE_RESOURCE_CLASS[job_type]
    except KeyError as exc:
        raise ValueError(f"Unknown job_type '{job_type}' - register it in job_registry.py") from exc


def code_version_for(job_type: str) -> str:
    return JOB_TYPE_CODE_VERSION.get(job_type, "v1")
