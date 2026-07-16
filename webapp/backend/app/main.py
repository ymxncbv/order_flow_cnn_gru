from __future__ import annotations

import threading

from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
import yaml

from src.common.config_loader import config_content_hash, validate_config_text
from src.common.hashing import content_hash
from webapp.backend.app.db import SessionLocal, init_db
from webapp.backend.app.job_registry import resource_class_for
from webapp.backend.app.logging_utils import tail_jsonl
from webapp.backend.app.models import ACTIVE_JOB_STATES, ConfigRevision, Job, StudyGeneration
from webapp.backend.app.schemas import (
    BacktestJobRequest,
    BacktestReportOut,
    BaselineJobRequest,
    CandleReportOut,
    CNNGRUEstimateOut,
    CNNGRUEstimateRequest,
    CNNGRUJobRequest,
    CNNGRUReportOut,
    ConfigCreateRequest,
    ConfigRevisionOut,
    ExperimentReportOut,
    FeatureBuildJobRequest,
    FeatureReportOut,
    FinalFoldFeaturesJobRequest,
    FinalFoldJobRequest,
    FinalFoldReportOut,
    FinalTestJobRequest,
    FinalTestReportOut,
    FoldReportOut,
    FreezeRequest,
    FundingIngestJobRequest,
    FundingManifestOut,
    IngestMonthRangeRequest,
    InterpretabilityJobRequest,
    InterpretabilityReportOut,
    JobOut,
    JobSubmitRequest,
    LabelBuildJobRequest,
    LabelReportOut,
    ManifestOut,
    PaperTradingJobRequest,
    PaperTradingStateOut,
    PrefixInvarianceJobRequest,
    PrefixInvarianceReportOut,
    PurgedFoldJobRequest,
    ReconciliationReportOut,
    StorageReportOut,
    StudyGenerationOut,
    TierUsageOut,
    WindowPlanOut,
)
from webapp.backend.app.storage import (
    InsufficientDiskSpaceError,
    cleanup_ephemeral_tiers,
    disk_status,
    tier_usage_report,
)
from webapp.backend.app.settings import settings
from webapp.backend.app.tasks import (
    TASK_DISPATCH,
    _load_root_config,
    reconcile_stale_jobs,
    succeeded_output_still_valid,
)

app = FastAPI(title="rnn_of orchestration API")

# Network-accessible by request: any origin may call this API. There is no authentication
# layer, so this is only appropriate on a trusted network (see settings.py host comment).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


_reconciler_stop = threading.Event()


def _reconciler_loop() -> None:
    """Runs inside the long-lived API process, independent of Huey, so stale-job recovery
    still happens even if the entire worker/consumer process has died (the exact failure
    mode this is meant to catch - relying only on a Huey periodic task would not survive
    that, since a dead consumer can't execute periodic tasks either)."""
    while not _reconciler_stop.wait(settings.heartbeat_stale_seconds):
        reconcile_stale_jobs()


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    reconcile_stale_jobs()
    threading.Thread(target=_reconciler_loop, daemon=True).start()


@app.on_event("shutdown")
def on_shutdown() -> None:
    _reconciler_stop.set()


# All backend routes live under /api so they never collide with the frontend's own
# client-side route paths (e.g. the SPA's /storage page vs. this API's /storage/usage) when
# both are proxied through the same Vite dev-server origin.
api = APIRouter(prefix="/api")


@api.get("/health")
def health() -> dict:
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Config revisions (FR-C: draft freely editable, committed is immutable)
# ---------------------------------------------------------------------------

@api.post("/configs", response_model=ConfigRevisionOut)
def create_or_update_draft(req: ConfigCreateRequest) -> ConfigRevision:
    try:
        validate_config_text(req.content_yaml)
    except (ValidationError, yaml.YAMLError) as exc:
        raise HTTPException(status_code=400, detail=f"invalid config: {exc}") from exc

    session = SessionLocal()
    try:
        latest = (
            session.query(ConfigRevision)
            .filter(ConfigRevision.name == req.name)
            .order_by(ConfigRevision.revision.desc())
            .first()
        )
        chash = config_content_hash(req.content_yaml)

        if latest is None:
            row = ConfigRevision(name=req.name, revision=1, status="draft",
                                  content_yaml=req.content_yaml, content_hash=chash)
            session.add(row)
        elif latest.status == "draft":
            latest.content_yaml = req.content_yaml
            latest.content_hash = chash
            row = latest
        else:  # committed -> new revision
            row = ConfigRevision(name=req.name, revision=latest.revision + 1, status="draft",
                                  content_yaml=req.content_yaml, content_hash=chash)
            session.add(row)

        session.commit()
        session.refresh(row)
        return row
    finally:
        session.close()


@api.post("/configs/{revision_id}/commit", response_model=ConfigRevisionOut)
def commit_config(revision_id: str) -> ConfigRevision:
    session = SessionLocal()
    try:
        row = session.get(ConfigRevision, revision_id)
        if row is None:
            raise HTTPException(status_code=404, detail="config revision not found")
        if row.status == "committed":
            raise HTTPException(status_code=409, detail="revision is already committed")
        row.status = "committed"
        from webapp.backend.app.models import _utcnow
        row.committed_at = _utcnow()
        session.commit()
        session.refresh(row)
        return row
    finally:
        session.close()


@api.get("/configs", response_model=list[ConfigRevisionOut])
def list_configs(name: str | None = None) -> list[ConfigRevision]:
    session = SessionLocal()
    try:
        q = session.query(ConfigRevision)
        if name:
            q = q.filter(ConfigRevision.name == name)
        return q.order_by(ConfigRevision.name, ConfigRevision.revision).all()
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

def submit_job_internal(job_type: str, params: dict, config_revision_id: str | None = None) -> Job:
    """Shared by the generic /jobs endpoint and job-type-specific endpoints (e.g. ingestion's
    month-range submission) so idempotency/dispatch logic lives in exactly one place."""
    try:
        resource_class = resource_class_for(job_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    from webapp.backend.app.job_registry import code_version_for

    idempotency_key = content_hash({
        "job_type": job_type,
        "params": params,
        "config_revision_id": config_revision_id,
        # FR-C: code version is part of job identity - a semantics change must yield a new
        # job, never dedup against results built with the old code.
        "code_version": code_version_for(job_type),
    })

    session = SessionLocal()
    try:
        existing = (
            session.query(Job)
            .filter(Job.idempotency_key == idempotency_key, Job.state.in_(ACTIVE_JOB_STATES))
            .order_by(Job.created_at.desc())
            .first()
        )
        if existing is not None:
            return existing  # dedup: identical job already queued/running (FR-C artifact lock)

        existing_succeeded = (
            session.query(Job)
            .filter(Job.idempotency_key == idempotency_key, Job.state == "SUCCEEDED")
            .order_by(Job.created_at.desc())
            .first()
        )
        if existing_succeeded is not None and succeeded_output_still_valid(existing_succeeded):
            return existing_succeeded  # requested artifact exists on disk - nothing to do
        # A SUCCEEDED row whose artifact has since been deleted must NOT satisfy the request
        # (FR-C: "check whether the requested artifact already exists and validates") - fall
        # through and dispatch a fresh build.

        job = Job(
            job_type=job_type,
            resource_class=resource_class,
            state="QUEUED",
            idempotency_key=idempotency_key,
            config_revision_id=config_revision_id,
            params=params,
        )
        session.add(job)
        session.commit()
        session.refresh(job)

        task_fn = TASK_DISPATCH[job_type]
        task_fn(job.id, params)
        return job
    finally:
        session.close()


@api.post("/jobs", response_model=JobOut)
def submit_job(req: JobSubmitRequest) -> Job:
    return submit_job_internal(req.job_type, req.params, req.config_revision_id)


@api.get("/jobs", response_model=list[JobOut])
def list_jobs(state: str | None = None) -> list[Job]:
    session = SessionLocal()
    try:
        q = session.query(Job)
        if state:
            q = q.filter(Job.state == state)
        return q.order_by(Job.created_at.desc()).all()
    finally:
        session.close()


@api.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str) -> Job:
    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job
    finally:
        session.close()


@api.get("/jobs/{job_id}/log")
def get_job_log(job_id: str, tail: int = Query(default=200, le=5000)) -> list[dict]:
    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        if not job.log_path:
            return []
        return tail_jsonl(job.log_path, tail)
    finally:
        session.close()


@api.post("/jobs/{job_id}/cancel", response_model=JobOut)
def cancel_job(job_id: str) -> Job:
    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        if job.state not in ("QUEUED", "RUNNING"):
            raise HTTPException(status_code=409, detail=f"cannot cancel job in state {job.state}")
        job.state = "CANCEL_REQUESTED"
        session.commit()
        session.refresh(job)
        return job
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Storage (FR-B)
# ---------------------------------------------------------------------------

@api.get("/storage/usage", response_model=StorageReportOut)
def storage_usage() -> StorageReportOut:
    tiers = tier_usage_report()
    disk = disk_status()
    return StorageReportOut(
        tiers=[TierUsageOut(tier=t.tier, bytes_used=t.bytes_used, permanent=t.permanent) for t in tiers],
        free_bytes=disk.free_bytes,
        total_bytes=disk.total_bytes,
        used_bytes=disk.used_bytes,
        safety_reserve_bytes=disk.safety_reserve_bytes,
    )


@api.post("/storage/cleanup")
def storage_cleanup(dry_run: bool = True) -> dict:
    removed = cleanup_ephemeral_tiers(dry_run=dry_run)
    return {"dry_run": dry_run, "removed": removed}


@api.get("/storage/preflight")
def storage_preflight(estimated_download_bytes: int = 0, estimated_temp_bytes: int = 0) -> dict:
    from webapp.backend.app.storage import preflight_check
    try:
        preflight_check(estimated_download_bytes, estimated_temp_bytes)
        return {"ok": True}
    except InsufficientDiskSpaceError as exc:
        return {"ok": False, "reason": str(exc)}


# ---------------------------------------------------------------------------
# Ingestion (Milestone 1, FR-A)
# ---------------------------------------------------------------------------

def _iter_months(start_year: int, start_month: int, end_year: int, end_month: int):
    y, m = start_year, start_month
    while (y, m) <= (end_year, end_month):
        yield y, m
        m += 1
        if m == 13:
            m = 1
            y += 1


@api.post("/ingestion/jobs", response_model=list[JobOut])
def submit_ingestion_range(req: IngestMonthRangeRequest) -> list[Job]:
    from src.common.config_loader import load_base_config

    cfg = load_base_config()
    expected_iso = cfg.source.expected_min_timestamp_utc
    expected_year_month = (
        int(expected_iso[0:4]), int(expected_iso[5:7])
    )

    months = list(_iter_months(req.start_year, req.start_month, req.end_year, req.end_month))
    if not months:
        raise HTTPException(status_code=400, detail="empty month range")

    jobs = []
    for year, month in months:
        is_first_month = (year, month) == expected_year_month
        params = {
            "symbol": req.symbol,
            "year": year,
            "month": month,
            "expected_min_timestamp_utc": expected_iso if is_first_month else None,
            "is_first_month": is_first_month,
        }
        jobs.append(submit_job_internal("ingest_month", params))
    return jobs


@api.get("/ingestion/manifests", response_model=list[ManifestOut])
def get_ingestion_manifests(symbol: str | None = None) -> list[dict]:
    from dataclasses import asdict

    from src.ingestion.manifest import list_manifests

    records = list_manifests()
    if symbol:
        records = [r for r in records if r.symbol == symbol]
    records.sort(key=lambda r: (r.symbol, r.year, r.month))
    return [asdict(r) for r in records]


# ---------------------------------------------------------------------------
# Candles (Milestone 2)
# ---------------------------------------------------------------------------

@api.post("/candles/jobs", response_model=list[JobOut])
def submit_candle_build_range(req: IngestMonthRangeRequest) -> list[Job]:
    months = list(_iter_months(req.start_year, req.start_month, req.end_year, req.end_month))
    if not months:
        raise HTTPException(status_code=400, detail="empty month range")
    jobs = []
    for year, month in months:
        params = {"symbol": req.symbol, "year": year, "month": month}
        jobs.append(submit_job_internal("build_candles", params))
    return jobs


@api.post("/candles/enrichment-cache/jobs", response_model=list[JobOut])
def submit_enrichment_cache_rebuild(req: IngestMonthRangeRequest) -> list[Job]:
    months = list(_iter_months(req.start_year, req.start_month, req.end_year, req.end_month))
    if not months:
        raise HTTPException(status_code=400, detail="empty month range")
    jobs = []
    for year, month in months:
        params = {"symbol": req.symbol, "year": year, "month": month}
        jobs.append(submit_job_internal("rebuild_enrichment_cache", params))
    return jobs


@api.get("/candles/reports", response_model=list[CandleReportOut])
def get_candle_reports(symbol: str | None = None) -> list[dict]:
    from src.candles.build import list_candle_reports

    reports = list_candle_reports()
    if symbol:
        reports = [r for r in reports if r["symbol"] == symbol]
    reports.sort(key=lambda r: (r["symbol"], r["year"], r["month"]))
    return reports


# ---------------------------------------------------------------------------
# Features (Milestone 3)
# ---------------------------------------------------------------------------

@api.get("/features/window-plan", response_model=WindowPlanOut)
def get_window_plan(symbol: str = "BTCUSDT", config_revision_id: str | None = None) -> WindowPlanOut:
    from src.features.build import available_candle_range, MissingMonthDataError
    from src.features.window_planner import plan_windows

    session = SessionLocal()
    try:
        try:
            cfg = _load_root_config(config_revision_id, session)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            earliest_ms, latest_ms = available_candle_range(symbol)
        except MissingMonthDataError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        plan = plan_windows(symbol, earliest_ms, latest_ms, cfg.splits)
        return WindowPlanOut(
            symbol=plan.symbol,
            earliest_available_ms=plan.earliest_available_ms,
            latest_available_ms=plan.latest_available_ms,
            holdout_start_ms=plan.holdout_start_ms,
            holdout_end_ms=plan.holdout_end_ms,
            folds=[f.__dict__ for f in plan.folds],
            insufficient_data_reason=plan.insufficient_data_reason,
        )
    finally:
        session.close()


@api.post("/features/jobs", response_model=JobOut)
def submit_feature_build(req: FeatureBuildJobRequest) -> Job:
    params = {"symbol": req.symbol, "fold_id": req.fold_id}
    if req.config_revision_id:
        params["config_revision_id"] = req.config_revision_id
    return submit_job_internal("build_fold_features", params, req.config_revision_id)


@api.get("/features/reports", response_model=list[FeatureReportOut])
def get_feature_reports(symbol: str | None = None) -> list[dict]:
    from src.features.build import list_feature_reports

    reports = list_feature_reports()
    if symbol:
        reports = [r for r in reports if r["symbol"] == symbol]
    reports.sort(key=lambda r: (r["symbol"], r["fold_id"]))
    return reports


@api.post("/features/prefix-invariance/jobs", response_model=JobOut)
def submit_prefix_invariance_check(req: PrefixInvarianceJobRequest) -> Job:
    params = {"symbol": req.symbol, "artifact_id": req.artifact_id}
    return submit_job_internal("check_prefix_invariance", params)


@api.get("/features/prefix-invariance/reports/{symbol}/{artifact_id}",
         response_model=PrefixInvarianceReportOut | None)
def get_prefix_invariance_report_endpoint(symbol: str, artifact_id: str) -> dict | None:
    from src.features.build import get_prefix_invariance_report

    return get_prefix_invariance_report(symbol, artifact_id)


@api.get("/features/footprint-heatmap/{symbol}/{artifact_id}")
def get_footprint_heatmap(symbol: str, artifact_id: str,
                           max_candles: int = 300) -> dict:
    import numpy as np
    import pyarrow.parquet as pq

    from src.features.build import artifact_dir
    from src.common.paths import FEATURES_ROOT

    fold_dir = artifact_dir(FEATURES_ROOT, symbol, artifact_id)
    footprint_path = fold_dir / "footprints.npy"
    scalars_path = fold_dir / "scalars.parquet"
    if not footprint_path.exists():
        raise HTTPException(status_code=404, detail="footprints not found for this artifact_id")

    footprints = np.load(footprint_path)  # [N, 2, 65]
    candle_start_ms = pq.read_table(str(scalars_path), columns=["candle_start_ms", "is_valid"])
    starts = candle_start_ms.column("candle_start_ms").to_numpy(zero_copy_only=False)

    n = footprints.shape[0]
    if n > max_candles:
        idx = np.linspace(0, n - 1, max_candles).astype(int)
    else:
        idx = np.arange(n)

    return {
        "candle_start_ms": starts[idx].tolist(),
        "volume_shape": footprints[idx, 0, :].tolist(),
        "delta_shape": footprints[idx, 1, :].tolist(),
        "number_of_bins": footprints.shape[2],
        "sampled_candles": len(idx),
        "total_candles": n,
    }


# ---------------------------------------------------------------------------
# Labels & purged folds (Milestone 4)
# ---------------------------------------------------------------------------

@api.post("/labels/jobs", response_model=JobOut)
def submit_label_build(req: LabelBuildJobRequest) -> Job:
    params = {"symbol": req.symbol}
    if req.config_revision_id:
        params["config_revision_id"] = req.config_revision_id
    return submit_job_internal("build_labels", params, req.config_revision_id)


@api.get("/labels/reports", response_model=list[LabelReportOut])
def get_label_reports(symbol: str | None = None) -> list[dict]:
    from src.labels.build import list_label_reports

    reports = list_label_reports()
    if symbol:
        reports = [r for r in reports if r["symbol"] == symbol]
    reports.sort(key=lambda r: (r["symbol"], r["artifact_id"]))
    return reports


@api.post("/folds/jobs", response_model=JobOut)
def submit_purged_fold_build(req: PurgedFoldJobRequest) -> Job:
    params = {"symbol": req.symbol, "fold_id": req.fold_id,
              "label_artifact_id": req.label_artifact_id}
    if req.config_revision_id:
        params["config_revision_id"] = req.config_revision_id
    return submit_job_internal("build_purged_folds", params, req.config_revision_id)


@api.get("/folds/reports", response_model=list[FoldReportOut])
def get_fold_reports(symbol: str | None = None) -> list[dict]:
    from src.labels.purged_folds import list_fold_reports

    reports = list_fold_reports()
    if symbol:
        reports = [r for r in reports if r["symbol"] == symbol]
    reports.sort(key=lambda r: (r["symbol"], r["fold_id"], r["artifact_id"]))
    return reports


@api.get("/folds/label-distribution/{symbol}/{artifact_id}")
def get_label_distribution(symbol: str, artifact_id: str, segment: str | None = None) -> dict:
    """Per-segment label distributions over included samples. The HOLDOUT segment is sealed
    (FR-E): requesting it explicitly is a hard 403, and the general response only ever carries
    its row count - label_distribution_by_segment() itself never computes holdout statistics,
    so there is no code path from this API to a holdout target distribution."""
    from src.labels.purged_folds import SEGMENT_HOLDOUT, label_distribution_by_segment

    if segment == SEGMENT_HOLDOUT:
        raise HTTPException(
            status_code=403,
            detail="HOLDOUT is sealed (FR-E): its label distribution is not accessible "
                   "outside the frozen-final-test flow (Milestone 8)",
        )
    try:
        dist = label_distribution_by_segment(symbol, artifact_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if segment is not None:
        if segment not in dist["segments"]:
            raise HTTPException(status_code=404, detail=f"unknown segment {segment!r}")
        return {"segments": {segment: dist["segments"][segment]}, "warnings": dist["warnings"]}
    return dist


# ---------------------------------------------------------------------------
# Baseline experiments (Milestone 5)
# ---------------------------------------------------------------------------

@api.post("/experiments/jobs", response_model=JobOut)
def submit_baseline_run(req: BaselineJobRequest) -> Job:
    params = {"symbol": req.symbol, "fold_artifact_id": req.fold_artifact_id,
              "feature_artifact_id": req.feature_artifact_id}
    if req.config_revision_id:
        params["config_revision_id"] = req.config_revision_id
    return submit_job_internal("run_baselines", params, req.config_revision_id)


@api.get("/experiments/reports", response_model=list[ExperimentReportOut])
def get_experiment_reports(symbol: str | None = None) -> list[dict]:
    from src.models.baselines import list_experiment_reports

    reports = list_experiment_reports()
    if symbol:
        reports = [r for r in reports if r["symbol"] == symbol]
    reports.sort(key=lambda r: (r["symbol"], r["fold_id"], r["artifact_id"]))
    return reports


# ---------------------------------------------------------------------------
# CNN-GRU training (Milestone 6)
# ---------------------------------------------------------------------------

@api.post("/training/cnn-gru/estimate", response_model=CNNGRUEstimateOut)
def estimate_cnn_gru(req: CNNGRUEstimateRequest) -> dict:
    """Milestone plan: "estimated job count/GPU runs/storage shown before submission" (FR-C).
    Pure computation - no artifacts are read, so this works even before a fold/feature
    artifact pair has been chosen."""
    from src.models.cnn_gru_trainer import InvalidStageError, estimate_cnn_gru_run

    session = SessionLocal()
    try:
        try:
            cfg = _load_root_config(req.config_revision_id, session)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        sequence_length = req.sequence_length or cfg.dataset.primary_sequence_length
        try:
            return estimate_cnn_gru_run(req.stage, sequence_length, cfg.model.model_dump(),
                                         cfg.training.model_dump())
        except InvalidStageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        session.close()


@api.post("/training/cnn-gru/jobs", response_model=JobOut)
def submit_cnn_gru_run(req: CNNGRUJobRequest) -> Job:
    params = {"symbol": req.symbol, "fold_artifact_id": req.fold_artifact_id,
              "feature_artifact_id": req.feature_artifact_id, "stage": req.stage}
    if req.sequence_length is not None:
        params["sequence_length"] = req.sequence_length
    if req.config_revision_id:
        params["config_revision_id"] = req.config_revision_id
    return submit_job_internal("run_cnn_gru", params, req.config_revision_id)


@api.get("/training/cnn-gru/reports", response_model=list[CNNGRUReportOut])
def get_cnn_gru_reports(symbol: str | None = None) -> list[dict]:
    from src.models.cnn_gru_trainer import list_cnn_gru_reports

    reports = list_cnn_gru_reports()
    if symbol:
        reports = [r for r in reports if r["symbol"] == symbol]
    reports.sort(key=lambda r: (r["symbol"], r["fold_id"], r["artifact_id"]))
    return reports


# ---------------------------------------------------------------------------
# Funding ingestion (Milestone 7, FR-F)
# ---------------------------------------------------------------------------

@api.post("/funding/jobs", response_model=JobOut)
def submit_funding_ingest(req: FundingIngestJobRequest) -> Job:
    params = {"symbol": req.symbol, "start_ms": req.start_ms, "end_ms": req.end_ms}
    return submit_job_internal("ingest_funding", params, None)


@api.get("/funding/manifests", response_model=list[FundingManifestOut])
def get_funding_manifests(symbol: str | None = None) -> list[dict]:
    from src.funding.manifest import list_funding_manifests

    manifests = list_funding_manifests()
    if symbol:
        manifests = [m for m in manifests if m["symbol"] == symbol]
    manifests.sort(key=lambda m: (m["symbol"], m["range_start_ms"]))
    return manifests


# ---------------------------------------------------------------------------
# Backtesting (Milestone 7)
# ---------------------------------------------------------------------------

@api.post("/backtest/jobs", response_model=JobOut)
def submit_backtest_run(req: BacktestJobRequest) -> Job:
    params = {"symbol": req.symbol, "cnn_gru_artifact_id": req.cnn_gru_artifact_id,
              "variant": req.variant, "seed": req.seed}
    if req.config_revision_id:
        params["config_revision_id"] = req.config_revision_id
    return submit_job_internal("run_backtest", params, req.config_revision_id)


@api.get("/backtest/reports", response_model=list[BacktestReportOut])
def get_backtest_reports(symbol: str | None = None) -> list[dict]:
    from src.backtest.backtest_runner import list_backtest_reports

    reports = list_backtest_reports()
    if symbol:
        reports = [r for r in reports if r["symbol"] == symbol]
    reports.sort(key=lambda r: (r["symbol"], r["artifact_id"]))
    return reports


# ---------------------------------------------------------------------------
# Milestone 8: Frozen Final Test (FR-E) - the frozen candidate reuses the EXISTING
# /training/cnn-gru/jobs endpoint unchanged (stage="frozen_candidate" against these artifacts).
# ---------------------------------------------------------------------------

@api.post("/final_test/final_fold/jobs", response_model=JobOut)
def submit_final_fold_build(req: FinalFoldJobRequest) -> Job:
    params = {"symbol": req.symbol, "reference_fold_artifact_id": req.reference_fold_artifact_id,
              "label_artifact_id": req.label_artifact_id}
    if req.config_revision_id:
        params["config_revision_id"] = req.config_revision_id
    return submit_job_internal("build_final_fold", params, req.config_revision_id)


@api.get("/final_test/final_fold/reports", response_model=list[FinalFoldReportOut])
def get_final_fold_reports(symbol: str | None = None) -> list[dict]:
    from src.final_test.final_fold import list_final_fold_reports

    reports = list_final_fold_reports()
    if symbol:
        reports = [r for r in reports if r["symbol"] == symbol]
    reports.sort(key=lambda r: (r["symbol"], r["artifact_id"]))
    return reports


@api.post("/final_test/final_fold_features/jobs", response_model=JobOut)
def submit_final_fold_features_build(req: FinalFoldFeaturesJobRequest) -> Job:
    params = {"symbol": req.symbol, "reference_fold_artifact_id": req.reference_fold_artifact_id}
    if req.config_revision_id:
        params["config_revision_id"] = req.config_revision_id
    return submit_job_internal("build_final_fold_features", params, req.config_revision_id)


def _rerun_eligible(attempts: list[dict]) -> bool:
    """The ONLY gate for whether a new final-test attempt may ever be submitted (external
    review's governance fix): the SYSTEM-recorded outcome of the most recent attempt, never a
    human-supplied justification. Eligible exactly when no attempt has run yet, or the most
    recent attempt was a genuine operational failure that exposed no usable result. A successful
    attempt, or a failure that already touched HOLDOUT (FAILURE_WITH_USABLE_RESULT), permanently
    closes this study generation - a scientific/configuration change requires a NEW study
    generation and a new unseen evaluation period, never a rerun of this one."""
    if not attempts:
        return True
    last = attempts[-1]
    return last["outcome"] == "OPERATIONAL_FAILURE" and last["usable_result"] is False


def _study_generation_out(row: StudyGeneration, record: dict | None = None) -> dict:
    if record is None:
        from src.final_test.freeze import load_study_generation
        record = load_study_generation(row.symbol, row.id)
    attempts = row.attempts or []
    last_success = next((a for a in reversed(attempts) if a["outcome"] == "SUCCESS"), None)
    return {
        "study_generation_id": row.id,
        "symbol": row.symbol,
        # Purely a display label derived from _rerun_eligible - the endpoint gate below always
        # recomputes eligibility fresh from `attempts`, never trusts this string.
        "status": "OPEN" if _rerun_eligible(attempts) else "CLOSED",
        "frozen_at_utc": record["frozen_at_utc"],
        "git_commit": record["git_commit"],
        "config_revision_id": record["config_revision_id"],
        "frozen_decisions": record["frozen_decisions"],
        "attempts": attempts,
        "rerun_eligible": _rerun_eligible(attempts),
        "final_test_report_path": last_success["report_path"] if last_success else None,
    }


@api.post("/final_test/freeze", response_model=StudyGenerationOut)
def freeze_study_generation_endpoint(req: FreezeRequest) -> dict:
    from src.common.config_loader import load_base_config
    from src.common.paths import REPORTS_ROOT
    from src.final_test.freeze import (
        STUDY_GENERATION_REPORT_FILENAME,
        FreezeValidationError,
        build_study_generation_record,
        freeze_study_generation,
        study_generation_artifact_dir,
    )

    session = SessionLocal()
    try:
        if req.config_revision_id:
            row = session.get(ConfigRevision, req.config_revision_id)
            if row is None:
                raise HTTPException(status_code=404, detail="config revision not found")
            if row.status != "committed":
                raise HTTPException(
                    status_code=409,
                    detail="config revision must be committed before freezing a study generation (FR-C/FR-E)",
                )
            cfg = validate_config_text(row.content_yaml)
        else:
            cfg = load_base_config()

        try:
            record = build_study_generation_record(
                req.symbol, req.final_fold_artifact_id, req.feature_artifact_id,
                req.cnn_gru_artifact_id, req.variant, req.seed, cfg.costs.model_dump(),
                {k: v.model_dump() for k, v in cfg.backtest.cost_scenario_values.items()},
                req.cost_scenario, req.latency_scenario_ms, req.config_revision_id,
            )
        except FreezeValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        record = freeze_study_generation(record)
        study_generation_id = record["study_generation_id"]

        db_row = session.get(StudyGeneration, study_generation_id)
        if db_row is None:
            report_path = str(study_generation_artifact_dir(REPORTS_ROOT, req.symbol, study_generation_id)
                               / STUDY_GENERATION_REPORT_FILENAME)
            db_row = StudyGeneration(
                id=study_generation_id, symbol=req.symbol, report_path=report_path,
            )
            session.add(db_row)
            session.commit()
            session.refresh(db_row)
        return _study_generation_out(db_row, record)
    finally:
        session.close()


@api.get("/final_test/study_generations", response_model=list[StudyGenerationOut])
def list_study_generations_endpoint(symbol: str | None = None) -> list[dict]:
    session = SessionLocal()
    try:
        query = session.query(StudyGeneration)
        if symbol:
            query = query.filter(StudyGeneration.symbol == symbol)
        rows = query.order_by(StudyGeneration.created_at.desc()).all()
        return [_study_generation_out(r) for r in rows]
    finally:
        session.close()


@api.get("/final_test/study_generations/{study_generation_id}")
def get_study_generation_detail(study_generation_id: str) -> dict:
    import json as _json
    from pathlib import Path as _Path

    from src.final_test.acceptance_checklist import evaluate_acceptance_checklist

    session = SessionLocal()
    try:
        row = session.get(StudyGeneration, study_generation_id)
        if row is None:
            raise HTTPException(status_code=404, detail="study generation not found")
        out = _study_generation_out(row)
        final_test_report = None
        report_path = out["final_test_report_path"]
        if report_path and _Path(report_path).exists():
            final_test_report = _json.loads(_Path(report_path).read_text())
        out["acceptance_checklist"] = evaluate_acceptance_checklist(
            row.symbol, out, final_test_report=final_test_report)
        return out
    finally:
        session.close()


@api.post("/final_test/jobs", response_model=JobOut)
def submit_final_test_run(req: FinalTestJobRequest) -> Job:
    """Governance fix (external review): eligibility is decided ENTIRELY by
    _rerun_eligible(row.attempts) - the SYSTEM-recorded outcome of the most recent attempt.
    There is no request field that can grant access on its own (FinalTestJobRequest carries only
    study_generation_id, deliberately); a human cannot argue their way past a SUCCESS or a
    FAILURE_WITH_USABLE_RESULT outcome - a new study generation over a new unseen period is the
    only path forward from there."""
    session = SessionLocal()
    try:
        row = session.get(StudyGeneration, req.study_generation_id)
        if row is None:
            raise HTTPException(status_code=404, detail="study generation not found")
        attempts = row.attempts or []
        if not _rerun_eligible(attempts):
            last = attempts[-1]
            raise HTTPException(
                status_code=409,
                detail=(
                    "study generation is permanently closed - its most recent final-test "
                    f"attempt (attempt {last['attempt']}) was recorded as {last['outcome']!r} "
                    "(usable_result="
                    f"{last['usable_result']}), which can never be rerun (FR-E); a scientific "
                    "or configuration change requires a NEW study generation and a new unseen "
                    "evaluation period, not a rerun of this one"
                ),
            )

        attempt = len(attempts) + 1
        params = {"symbol": req.symbol, "study_generation_id": req.study_generation_id,
                  "attempt": attempt}
        job = submit_job_internal("run_final_test", params, None)

        # Defense in depth: submit_job_internal may return an ALREADY-terminal job (FR-C's
        # idempotency dedup reusing a prior identical, still-valid submission) without ever
        # invoking run_final_test_task - which is the only place an attempt is normally
        # recorded. Backfill here so the attempts ledger can never silently miss a completed
        # attempt (_record_final_test_attempt is idempotent per attempt number, so this is safe
        # to call even when the task already recorded it itself).
        if job.state == "SUCCEEDED" and not any(a["attempt"] == attempt for a in (row.attempts or [])):
            from src.common.paths import REPORTS_ROOT
            from src.final_test.final_test_runner import (
                FINAL_TEST_REPORT_FILENAME,
                final_test_artifact_dir,
            )
            from webapp.backend.app.tasks import _record_final_test_attempt

            report_path = str(final_test_artifact_dir(REPORTS_ROOT, req.symbol,
                                                        req.study_generation_id, attempt)
                               / FINAL_TEST_REPORT_FILENAME)
            _record_final_test_attempt(
                session, req.study_generation_id, attempt=attempt, job_id=job.id,
                outcome="SUCCESS", usable_result=True, failure_reason=None,
                report_path=report_path,
            )
        elif job.state == "FAILED" and not any(a["attempt"] == attempt for a in (row.attempts or [])):
            # Conservatively unknown - a dedup-reused stale FAILED job no longer carries its
            # original exception classification, so this can never be assumed safe/retriable.
            from webapp.backend.app.tasks import _record_final_test_attempt

            _record_final_test_attempt(
                session, req.study_generation_id, attempt=attempt, job_id=job.id,
                outcome="FAILURE_WITH_USABLE_RESULT", usable_result=True,
                failure_reason=job.error_message or "reused a prior FAILED job of unknown origin",
                report_path=None,
            )
        return job
    finally:
        session.close()


@api.get("/final_test/reports", response_model=list[FinalTestReportOut])
def get_final_test_reports(symbol: str | None = None) -> list[dict]:
    from src.final_test.final_test_runner import list_final_test_reports

    reports = list_final_test_reports()
    if symbol:
        reports = [r for r in reports if r["symbol"] == symbol]
    reports.sort(key=lambda r: (r["symbol"], r["study_generation_id"]))
    return reports


# ---------------------------------------------------------------------------
# Milestone 9: Paper Trading. The ONLY official entry point requires an existing frozen
# study_generation_id (FR-E-adjacent: paper trading must evaluate the exact configuration
# Milestone 8 froze, never a directly-picked checkpoint) - PaperTradingJobRequest carries no
# other configuration field. Cancellation reuses the existing generic POST /jobs/{id}/cancel;
# the collector's own run loop (src.live.collector.run_collector) polls cancel_cb() and stops
# cleanly, which run_paper_trading_task then reflects as job.state == "CANCELLED".
# ---------------------------------------------------------------------------

def _paper_trading_state_out(row, job: Job) -> dict:
    return {
        "job_id": row.job_id, "symbol": row.symbol,
        "study_generation_id": row.study_generation_id, "job_state": job.state,
        "last_processed_agg_trade_id": row.last_processed_agg_trade_id,
        "next_expected_candle_start_ms": row.next_expected_candle_start_ms,
        "open_position": row.open_position, "recent_trades": row.recent_trades,
        "drift_snapshot": row.drift_snapshot, "last_decision": row.last_decision,
        "updated_at": row.updated_at,
    }


@api.post("/paper_trading/jobs", response_model=JobOut)
def submit_paper_trading_run(req: PaperTradingJobRequest) -> Job:
    session = SessionLocal()
    try:
        row = session.get(StudyGeneration, req.study_generation_id)
        if row is None:
            raise HTTPException(status_code=404, detail="study generation not found")
        if row.symbol != req.symbol:
            raise HTTPException(
                status_code=400,
                detail=f"study generation {req.study_generation_id} was frozen for symbol "
                       f"{row.symbol!r}, not {req.symbol!r}",
            )
        params = {"symbol": req.symbol, "study_generation_id": req.study_generation_id}
        return submit_job_internal("run_paper_trading", params, None)
    finally:
        session.close()


@api.get("/paper_trading/state/{job_id}", response_model=PaperTradingStateOut)
def get_paper_trading_state(job_id: str) -> dict:
    from webapp.backend.app.models import PaperTradingState

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        row = session.get(PaperTradingState, job_id)
        if row is None:
            raise HTTPException(status_code=404, detail="paper trading state not found for this job")
        return _paper_trading_state_out(row, job)
    finally:
        session.close()


@api.get("/paper_trading/reconciliation/{date}", response_model=ReconciliationReportOut)
def get_paper_trading_reconciliation(date: str, job_id: str) -> dict:
    from dataclasses import asdict

    from webapp.backend.app.models import PaperTradingState
    from src.live.reconciliation import build_daily_reconciliation_report, load_resolved_trades

    session = SessionLocal()
    try:
        row = session.get(PaperTradingState, job_id)
        if row is None:
            raise HTTPException(status_code=404, detail="paper trading state not found for this job")
        from pathlib import Path as _Path

        trades = load_resolved_trades(_Path(row.trade_ledger_path))
        report = build_daily_reconciliation_report(trades, date)
        return asdict(report)
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Post-Milestone-9: model-interpretability tooling (ablation + partial dependence against an
# already-trained CNN-GRU checkpoint's real outer-evaluation segment). Not part of
# systemplan.txt itself - a project-requested addition, following the exact same job/artifact
# orchestration pattern as every other milestone.
# ---------------------------------------------------------------------------

@api.post("/interpretability/jobs", response_model=JobOut)
def submit_interpretability_run(req: InterpretabilityJobRequest) -> Job:
    params = {
        "symbol": req.symbol, "fold_artifact_id": req.fold_artifact_id,
        "feature_artifact_id": req.feature_artifact_id,
        "cnn_gru_artifact_id": req.cnn_gru_artifact_id, "variant": req.variant,
        "seed": req.seed, "sequence_length": req.sequence_length,
    }
    if req.config_revision_id:
        params["config_revision_id"] = req.config_revision_id
    return submit_job_internal("run_interpretability", params, req.config_revision_id)


@api.get("/interpretability/reports", response_model=list[InterpretabilityReportOut])
def get_interpretability_reports(symbol: str | None = None) -> list[dict]:
    from src.interpretability.build import list_interpretability_reports

    reports = list_interpretability_reports()
    if symbol:
        reports = [r for r in reports if r["symbol"] == symbol]
    reports.sort(key=lambda r: (r["symbol"], r["artifact_id"]))
    return reports


app.include_router(api)
