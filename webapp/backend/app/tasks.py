"""Huey worker-side task functions plus stale-job reconciliation (FR-C).

Real pipeline job types (ingestion, candle build, feature build, training, ...) are added in
later milestones by registering a job_type in job_registry.py and a task function here that
follows the same pattern as dummy_job: resource-slot check -> RUNNING -> heartbeat loop with
cancellation checks -> atomic completion marker -> SUCCEEDED/FAILED.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time

from huey import crontab

from src.candles.build import build_month_candles, rebuild_enriched_cache
from src.candles.candle_builder import CandleInvariantError, EmptyPartitionError
from src.candles.canonical import ConflictingDuplicateError
from src.candles.coverage import PartitionCoverageError, UnsortedBronzeError
from src.candles.enrichment import GridMappingError, InvalidCandleGridError
from src.common.config_loader import load_base_config, validate_config_text
from src.features.build import (
    FeatureArtifactValidationError,
    MissingMonthDataError,
    artifact_dir,
    available_candle_range,
    build_final_fold_features,
    build_fold_features,
    load_candles_for_range,
)
from src.features.calibration import InsufficientCalibrationDataError
from src.features.footprint import FootprintInvariantError
from src.features.prefix_invariance import PrefixInvarianceError, check_scalar_prefix_invariance
from src.features.scalars import ScalarFeatureConfig
from src.features.scaling import InsufficientScalingDataError
from src.features.window_planner import InsufficientDataError, plan_final_fold_window, plan_windows
from src.labels.build import LabelArtifactValidationError, build_labels
from src.labels.purged_folds import (
    FOLD_DEFINITION_FILENAME,
    FoldArtifactValidationError,
    IncompatibleArtifactsError,
    LabelTimeError,
    SplitLeakageError,
    build_purged_fold,
)
from src.labels.purged_folds import fold_artifact_dir as _dev_fold_artifact_dir
from src.labels.triple_barrier import CostsNotConfiguredError
from src.models.baselines import InsufficientBaselineDataError, build_baseline_experiment
from src.models.calibration import TemperatureFitError
from src.models.cnn_gru_trainer import (
    CNNGRUArtifactValidationError,
    InsufficientSeedsError,
    InsufficientTrainingDataError,
    InvalidStageError,
    run_cnn_gru_experiment,
)
from src.models.dataset import IncompatibleAssemblyError
from src.common.paths import DATASETS_ROOT, FEATURES_ROOT, LABELS_ROOT, REPORTS_ROOT
from src.backtest.backtest_runner import (
    BacktestArtifactValidationError,
    InsufficientOuterDataError,
    resolve_cost_scenarios,
    run_backtest,
)
from src.funding.downloader import FundingDownloadError
from src.funding.manifest import (
    FundingArtifactValidationError,
    InsufficientFundingCoverageError,
    build_funding_history,
)
from src.funding.normalizer import FundingNormalizationError
from src.models.inference import CheckpointNotFoundError
from src.final_test.final_fold import FINAL_FOLD_DEFINITION_FILENAME, build_final_fold
from src.final_test.final_test_runner import (
    FINAL_TEST_REPORT_FILENAME,
    final_test_artifact_dir,
    run_final_test,
)
from src.final_test.freeze import FreezeValidationError
from src.ingestion.bronze_writer import BronzeValidationError
from src.ingestion.downloader import ChecksumMismatchError, DownloadError, head_content_length, zip_url
from src.ingestion.ingest import MissingHistoryError, ingest_month
from src.ingestion.parser import AggTradeParseError
from webapp.backend.app.db import SessionLocal
from webapp.backend.app.huey_app import huey
from webapp.backend.app.job_registry import code_version_for
from webapp.backend.app.logging_utils import JobLogger
from webapp.backend.app.models import ConfigRevision, Job
from webapp.backend.app.settings import settings
from webapp.backend.app.storage import InsufficientDiskSpaceError, preflight_check

WORKER_ID = f"worker-{os.getpid()}"


def _utcnow() -> dt.datetime:
    return dt.datetime.utcnow()  # naive UTC, consistent with models._utcnow


def _marker_path(job_id: str) -> str:
    return str(settings.scratch_dir / f"dummy_job_{job_id}.marker")


def _has_resource_slot(session, resource_class: str) -> bool:
    limit = settings.resource_limits.get(resource_class, 1)
    running_count = (
        session.query(Job)
        .filter(Job.resource_class == resource_class, Job.state == "RUNNING")
        .count()
    )
    return running_count < limit


@huey.task()
def dummy_job(job_id: str, params: dict) -> None:
    """Verification task for Milestone 0: proves the job state machine, heartbeat, resource
    gating, cancellation, idempotent completion marker, and log streaming all work together.
    """
    duration_seconds = int(params.get("duration_seconds", 8))
    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return

        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        if job.state in ("SUCCEEDED",) and os.path.exists(_marker_path(job_id)):
            return  # already done (idempotent no-op if re-triggered)

        if not _has_resource_slot(session, job.resource_class):
            # No headroom in this resource class right now: re-schedule and try again shortly.
            dummy_job.schedule(args=(job_id, params), delay=2)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.progress_total = duration_seconds
        job.progress_current = 0
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("job started", job_type=job.job_type, duration_seconds=duration_seconds)

        for i in range(duration_seconds):
            time.sleep(1)
            session.refresh(job)
            if job.state == "CANCEL_REQUESTED":
                logger.info("cancellation observed, stopping")
                job.state = "CANCELLED"
                job.finished_at = _utcnow()
                session.commit()
                return
            job.progress_current = i + 1
            job.heartbeat_at = _utcnow()
            job.last_checkpoint = f"tick_{i + 1}"
            session.commit()
            logger.info("tick", progress=i + 1, total=duration_seconds)

        # Atomic completion marker, analogous to the atomic-rename publication step used by
        # real pipeline artifacts (FR-A step 10) - existence of the marker is what reconcile
        # checks to distinguish a truly finished job from one whose worker died mid-flight.
        with open(_marker_path(job_id), "w") as f:
            f.write(_utcnow().isoformat())

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = job_id
        session.commit()
        logger.info("job succeeded")
    finally:
        session.close()


class _ThrottledJobReporter:
    """Wraps progress_cb/should_abort for a long-running task so we don't hammer SQLite with
    a commit on every download chunk (which can fire thousands of times for a large file).
    Cancellation is still checked on every call, just against an in-memory cached state that
    is refreshed from the DB at most once per `min_interval_seconds`."""

    def __init__(self, session, job: Job, logger: JobLogger, min_interval_seconds: float = 1.0):
        self.session = session
        self.job = job
        self.logger = logger
        self.min_interval_seconds = min_interval_seconds
        self._last_write = 0.0
        self._last_read = 0.0
        self._cancel_requested = False

    def progress_cb(self, stage: str, current: int, total: int | None) -> None:
        now = time.monotonic()
        if stage in ("done",) or now - self._last_write >= self.min_interval_seconds:
            self.job.current_stage = stage
            self.job.progress_current = current
            self.job.progress_total = total or 0
            self.job.heartbeat_at = _utcnow()
            self.job.last_checkpoint = stage
            self.session.commit()
            self._last_write = now
            self.logger.info("progress", stage=stage, current=current, total=total)

    def should_abort(self) -> bool:
        now = time.monotonic()
        if now - self._last_read >= self.min_interval_seconds:
            self.session.refresh(self.job)
            self._cancel_requested = self.job.state == "CANCEL_REQUESTED"
            self._last_read = now
        return self._cancel_requested


class HeartbeatPinger:
    """Pings a job's heartbeat_at from a background thread on a fixed interval, independent of
    whatever synchronous work the task is doing.

    Without this, a task whose progress_cb only fires at stage *transitions* (e.g. ingest_month
    reports "parsing" once and then blocks for minutes inside a single pyarrow call) can exceed
    heartbeat_stale_seconds during that one blocking call. reconcile_stale_jobs() would then
    mark it STALE and re-enqueue it while the original worker thread is still genuinely alive -
    producing two concurrent invocations. This happened in practice during Milestone 1
    verification against a real ~1.4GB archive. A dedicated liveness thread, decoupled from
    progress reporting, is the fix; job-scoped scratch/tmp paths (ingest.py's run_id parameter)
    are the defense-in-depth backstop in case it still happens for some other reason.
    """

    def __init__(self, job_id: str, interval_seconds: float = 5.0):
        self.job_id = job_id
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self.interval_seconds + 2)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            session = SessionLocal()
            try:
                job = session.get(Job, self.job_id)
                if job is not None and job.state == "RUNNING":
                    job.heartbeat_at = _utcnow()
                    session.commit()
            finally:
                session.close()


@huey.task()
def ingest_month_task(job_id: str, params: dict) -> None:
    """Milestone 1: runs the full FR-A ingestion transaction (download, verify, parse,
    write+validate Bronze, commit manifest, atomically publish, clean up scratch) as a
    resource-gated, cancellable, heartbeat-reporting job."""
    symbol = params["symbol"]
    year = int(params["year"])
    month = int(params["month"])
    expected_min_timestamp_utc = params.get("expected_min_timestamp_utc")
    is_first_month = bool(params.get("is_first_month", False))
    allow_missing_history_override = bool(params.get("allow_missing_history_override", False))

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return

        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        if not _has_resource_slot(session, job.resource_class):
            ingest_month_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)

        # FR-B: refuse to start a download that would risk running the disk below the
        # configured safety reserve. Extraction produces an uncompressed CSV roughly 5x the
        # zip size (observed on real BTCUSDT data), and the zip + CSV + Bronze tmp file all
        # coexist briefly, so the estimate uses a conservative multiplier over the zip size.
        try:
            content_length = head_content_length(zip_url(symbol, year, month)) or 0
        except Exception as exc:  # noqa: BLE001 - HEAD failing shouldn't block the real GET attempt
            logger.info("preflight HEAD request failed, skipping size estimate", error=str(exc))
            content_length = 0
        try:
            preflight_check(estimated_download_bytes=content_length,
                             estimated_temp_bytes=content_length * 6)
        except InsufficientDiskSpaceError as exc:
            job.state = "FAILED"
            job.error_message = f"disk preflight check failed: {exc}"
            job.finished_at = _utcnow()
            session.commit()
            logger.error("preflight check failed", error=str(exc))
            return

        logger.info("ingestion started", symbol=symbol, year=year, month=month)
        reporter = _ThrottledJobReporter(session, job, logger)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        try:
            try:
                record = ingest_month(
                    symbol, year, month,
                    expected_min_timestamp_utc=expected_min_timestamp_utc,
                    is_first_month=is_first_month,
                    allow_missing_history_override=allow_missing_history_override,
                    run_id=job_id,
                    progress_cb=reporter.progress_cb,
                    should_abort=reporter.should_abort,
                )
            except (ChecksumMismatchError, DownloadError, AggTradeParseError,
                    BronzeValidationError, MissingHistoryError) as exc:
                session.refresh(job)
                if job.state == "CANCEL_REQUESTED":
                    job.state = "CANCELLED"
                else:
                    job.state = "FAILED"
                    job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("ingestion failed", error=str(exc), error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = record.bronze_artifact_sha256
        job.current_stage = "done"
        job.progress_current = record.bronze_row_count
        job.progress_total = record.bronze_row_count
        session.commit()
        logger.info("ingestion succeeded", bronze_row_count=record.bronze_row_count,
                    expected_min_timestamp_check=record.expected_min_timestamp_check)
    finally:
        session.close()


@huey.task()
def build_candles_task(job_id: str, params: dict) -> None:
    """Milestone 2: builds the permanent 5-minute candle table for one month from Bronze,
    via the canonical (deduplicated) trade view. CPU-bound, no network."""
    symbol = params["symbol"]
    year = int(params["year"])
    month = int(params["month"])

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return

        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        if not _has_resource_slot(session, job.resource_class):
            build_candles_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("candle build started", symbol=symbol, year=year, month=month)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        def progress_cb(stage: str, current: int, total: int | None) -> None:
            job.current_stage = stage
            session.commit()
            logger.info("progress", stage=stage, current=current, total=total)

        try:
            try:
                result = build_month_candles(symbol, year, month, run_id=job_id,
                                              progress_cb=progress_cb)
            except (FileNotFoundError, ConflictingDuplicateError, CandleInvariantError,
                    EmptyPartitionError, PartitionCoverageError, UnsortedBronzeError) as exc:
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("candle build failed", error=str(exc), error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        # This computation has no natural checkpoint to interrupt mid-flight (unlike the
        # chunked download in ingest_month_task), so a cancel request that arrived while it was
        # running couldn't stop it - but the job's final state must still honestly reflect that
        # a cancellation was requested, rather than silently reporting SUCCEEDED and discarding
        # the user's intent.
        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            logger.info("candle build completed but cancellation was requested - marking CANCELLED",
                        output_written_anyway=result.candle_table_path)
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = result.candle_table_path
        job.current_stage = "done"
        job.progress_current = result.report.valid_candle_count
        job.progress_total = result.report.total_candle_slots
        session.commit()
        logger.info("candle build succeeded", report=vars(result.report),
                    coverage_start_ms=result.coverage_start_ms)
    finally:
        session.close()


@huey.task()
def rebuild_enrichment_cache_task(job_id: str, params: dict) -> None:
    """Rebuilds the ephemeral per-trade enriched-view cache for one month. Purely a cache
    operation: safe to delete the output and re-run this at any time (proved during Milestone 2
    verification - deleting and rebuilding produced a byte-identical file)."""
    symbol = params["symbol"]
    year = int(params["year"])
    month = int(params["month"])

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return

        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        if not _has_resource_slot(session, job.resource_class):
            rebuild_enrichment_cache_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("enrichment cache rebuild started", symbol=symbol, year=year, month=month)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        try:
            try:
                path = rebuild_enriched_cache(symbol, year, month, run_id=job_id)
            except (FileNotFoundError, ConflictingDuplicateError, EmptyPartitionError,
                    PartitionCoverageError, UnsortedBronzeError, InvalidCandleGridError,
                    GridMappingError) as exc:
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("enrichment cache rebuild failed", error=str(exc),
                             error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            logger.info("enrichment cache rebuild completed but cancellation was requested - "
                        "marking CANCELLED", output_written_anyway=str(path))
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = str(path)
        job.current_stage = "done"
        session.commit()
        logger.info("enrichment cache rebuild succeeded", path=str(path))
    finally:
        session.close()


def _load_root_config(config_revision_id: str | None, session):
    if config_revision_id:
        row = session.get(ConfigRevision, config_revision_id)
        if row is None:
            raise ValueError(f"config revision {config_revision_id} not found")
        return validate_config_text(row.content_yaml)
    return load_base_config()


@huey.task()
def build_fold_features_task(job_id: str, params: dict) -> None:
    """Milestone 3: builds footprints + scalar features + feature_transform.json for one fold
    of the current window plan. CPU-bound, no network."""
    symbol = params["symbol"]
    fold_id = int(params["fold_id"])
    config_revision_id = params.get("config_revision_id")

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            build_fold_features_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("feature build started", symbol=symbol, fold_id=fold_id)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        def progress_cb(stage: str, current: int, total: int | None) -> None:
            job.current_stage = stage
            session.commit()
            logger.info("progress", stage=stage, current=current, total=total)

        try:
            try:
                cfg = _load_root_config(config_revision_id, session)
                earliest_ms, latest_ms = available_candle_range(symbol)
                plan = plan_windows(symbol, earliest_ms, latest_ms, cfg.splits)
                matching = [f for f in plan.folds if f.fold_id == fold_id]
                if not matching:
                    raise ValueError(
                        f"fold_id {fold_id} not present in the current window plan "
                        f"(available fold ids: {[f.fold_id for f in plan.folds]})"
                    )
                fold = matching[0]

                result = build_fold_features(
                    symbol, fold,
                    footprint_config=cfg.footprint.model_dump(),
                    rolling_config=cfg.rolling.model_dump(),
                    scalar_config=cfg.scalars.model_dump(),
                    code_version=code_version_for("build_fold_features"),
                    run_id=job_id,
                    progress_cb=progress_cb,
                )
            except (MissingMonthDataError, InsufficientCalibrationDataError,
                    InsufficientScalingDataError, FootprintInvariantError,
                    FeatureArtifactValidationError, ValueError) as exc:
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("feature build failed", error=str(exc), error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            logger.info("feature build completed but cancellation was requested - marking CANCELLED",
                        output_written_anyway=result.transform_path)
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = result.artifact_id
        job.current_stage = "done"
        session.commit()
        logger.info("feature build succeeded", artifact_id=result.artifact_id,
                    feature_version=result.feature_version, reused_existing=result.reused_existing,
                    range_bps=result.calibration.range_bps, candle_count=result.candle_count)
    finally:
        session.close()


@huey.task()
def check_prefix_invariance_task(job_id: str, params: dict) -> None:
    """Mandatory prefix-invariance check (systemplan.txt 28.5) for an already-built fold
    artifact, addressed by its content-derived artifact_id."""
    symbol = params["symbol"]
    artifact_id = params["artifact_id"]

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            check_prefix_invariance_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("prefix invariance check started", symbol=symbol, artifact_id=artifact_id)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        try:
            import json as _json

            import pyarrow.parquet as pq

            fold_dir = artifact_dir(FEATURES_ROOT, symbol, artifact_id)
            transform = _json.loads((fold_dir / "feature_transform.json").read_text())
            scalars_table = pq.read_table(str(fold_dir / "scalars.parquet"))
            fw = transform["fold_window"]
            candles = load_candles_for_range(symbol, fw["fit_start_ms"], fw["outer_evaluation_end_ms"])
            lower_of = scalars_table.column("lower_overflow_fraction").to_numpy(zero_copy_only=False)
            upper_of = scalars_table.column("upper_overflow_fraction").to_numpy(zero_copy_only=False)
            rolling = transform["rolling_config"]
            scalar_cfg = ScalarFeatureConfig(
                volume_half_life=rolling["volume_half_life"],
                record_count_half_life=rolling["record_count_half_life"],
                volatility_short_half_life=rolling["volatility_short_half_life"],
                volatility_long_half_life=rolling["volatility_long_half_life"],
                sigma_floor=rolling["sigma_floor"],
                minimum_warmup_candles=rolling["minimum_warmup_candles"],
            )
            n = candles.num_rows
            cutoffs = sorted({c for c in (int(n * 0.25), int(n * 0.5), int(n * 0.75)) if c > 0})

            try:
                report = check_scalar_prefix_invariance(candles, lower_of, upper_of, scalar_cfg, cutoffs)
                report_dict = {"cutoff_indices": report.cutoff_indices, "passed": report.passed,
                               "max_abs_diff_by_feature": report.max_abs_diff_by_feature,
                               "failing_features": report.failing_features}
            except PrefixInvarianceError as exc:
                report_dict = {"cutoff_indices": cutoffs, "passed": False,
                               "max_abs_diff_by_feature": {}, "failing_features": [], "error": str(exc)}
                (fold_dir / "prefix_invariance_report.json").write_text(
                    _json.dumps(report_dict, indent=2, sort_keys=True)
                )
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("prefix invariance check FAILED", error=str(exc))
                return

            (fold_dir / "prefix_invariance_report.json").write_text(
                _json.dumps(report_dict, indent=2, sort_keys=True)
            )
        except (FileNotFoundError, MissingMonthDataError) as exc:
            job.state = "FAILED"
            job.error_message = str(exc)
            job.finished_at = _utcnow()
            session.commit()
            logger.error("prefix invariance check errored", error=str(exc))
            return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = "passed"
        job.current_stage = "done"
        session.commit()
        logger.info("prefix invariance check passed", cutoffs=cutoffs)
    finally:
        session.close()


@huey.task()
def build_labels_task(job_id: str, params: dict) -> None:
    """Milestone 4: builds the triple-barrier label artifact over the symbol's full available
    candle range (folds + holdout - labels are fold-independent; sealing happens at the
    sample-index/API layer, not by refusing to compute holdout labels)."""
    symbol = params["symbol"]
    config_revision_id = params.get("config_revision_id")

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            build_labels_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("label build started", symbol=symbol)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        def progress_cb(stage: str, current: int, total: int | None) -> None:
            job.current_stage = stage
            session.commit()
            logger.info("progress", stage=stage, current=current, total=total)

        try:
            try:
                cfg = _load_root_config(config_revision_id, session)
                earliest_ms, latest_ms = available_candle_range(symbol)
                result = build_labels(
                    symbol, earliest_ms, latest_ms,
                    labels_config=cfg.labels.model_dump(),
                    costs_config=cfg.costs.model_dump(),
                    time_config=cfg.time.model_dump(),
                    label_volatility_half_life=cfg.rolling.volatility_long_half_life,
                    code_version=code_version_for("build_labels"),
                    run_id=job_id,
                    progress_cb=progress_cb,
                )
            except (MissingMonthDataError, CostsNotConfiguredError,
                    LabelArtifactValidationError, ValueError) as exc:
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("label build failed", error=str(exc), error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = result.artifact_id
        job.current_stage = "done"
        session.commit()
        logger.info("label build succeeded", artifact_id=result.artifact_id,
                    decision_candle_count=result.decision_candle_count,
                    valid_label_count=result.valid_label_count,
                    same_ms_conflicts=result.same_ms_opposite_barrier_count,
                    reused_existing=result.reused_existing)
    finally:
        session.close()


@huey.task()
def build_purged_folds_task(job_id: str, params: dict) -> None:
    """Milestone 4: builds the purged sample index for one fold from a label artifact + the
    current window plan, sealing the HOLDOUT segment (FR-E) and running the fatal 28.6/28.7
    gates."""
    symbol = params["symbol"]
    fold_id = int(params["fold_id"])
    label_artifact_id = params["label_artifact_id"]
    config_revision_id = params.get("config_revision_id")

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            build_purged_folds_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("purged fold build started", symbol=symbol, fold_id=fold_id,
                    label_artifact_id=label_artifact_id)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        try:
            try:
                cfg = _load_root_config(config_revision_id, session)
                earliest_ms, latest_ms = available_candle_range(symbol)
                plan = plan_windows(symbol, earliest_ms, latest_ms, cfg.splits)
                matching = [f for f in plan.folds if f.fold_id == fold_id]
                if not matching:
                    raise ValueError(
                        f"fold_id {fold_id} not present in the current window plan "
                        f"(available fold ids: {[f.fold_id for f in plan.folds]})"
                    )
                result = build_purged_fold(
                    symbol, matching[0], plan.holdout_start_ms, plan.holdout_end_ms,
                    label_artifact_id,
                    embargo_candles=cfg.splits.strict_feature_embargo_candles,
                    minimum_warmup_candles=cfg.rolling.minimum_warmup_candles,
                    interval_ms=cfg.time.candle_interval_ms,
                    code_version=code_version_for("build_purged_folds"),
                    run_id=job_id,
                )
            except (MissingMonthDataError, SplitLeakageError, LabelTimeError,
                    IncompatibleArtifactsError, FoldArtifactValidationError,
                    FileNotFoundError, ValueError) as exc:
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("purged fold build failed", error=str(exc),
                             error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = result.artifact_id
        job.current_stage = "done"
        session.commit()
        logger.info("purged fold build succeeded", artifact_id=result.artifact_id,
                    segment_counts=result.segment_counts, purged_counts=result.purged_counts,
                    reused_existing=result.reused_existing)
    finally:
        session.close()


@huey.task()
def run_baselines_task(job_id: str, params: dict) -> None:
    """Milestone 5: BaselineTrainer. Assembles fit/inner_calibration/outer_evaluation (never
    HOLDOUT - src.models.dataset structurally cannot produce it) from one fold+feature
    artifact pair and trains/evaluates all 7 baselines (22.1-22.5), reporting outer-evaluation
    metrics only."""
    symbol = params["symbol"]
    fold_artifact_id = params["fold_artifact_id"]
    feature_artifact_id = params["feature_artifact_id"]
    config_revision_id = params.get("config_revision_id")

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            run_baselines_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("baseline experiment started", symbol=symbol,
                    fold_artifact_id=fold_artifact_id, feature_artifact_id=feature_artifact_id)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        try:
            try:
                cfg = _load_root_config(config_revision_id, session)
                result = build_baseline_experiment(
                    symbol, fold_artifact_id, feature_artifact_id, cfg.labels.class_order,
                    cfg.model.model_dump(), cfg.training.model_dump(),
                    seed=cfg.training.seeds[0],
                    code_version=code_version_for("run_baselines"),
                    run_id=job_id,
                )
            except (IncompatibleAssemblyError, InsufficientBaselineDataError, ValueError) as exc:
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("baseline experiment failed", error=str(exc),
                             error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = result.artifact_id
        job.current_stage = "done"
        session.commit()
        logger.info("baseline experiment succeeded", artifact_id=result.artifact_id,
                    baseline_count=len(result.baselines), reused_existing=result.reused_existing)
    finally:
        session.close()


@huey.task()
def run_cnn_gru_task(job_id: str, params: dict) -> None:
    """Milestone 6: CNNGRUTrainer. Trains the full CNN-GRU (systemplan.txt 19) on one fold's
    assembled sequence dataset at the requested staged-promotion level (smoke/screening/
    confirmation), always including the mandatory unweighted-loss ablation (20.4), with
    temperature calibration fit strictly on inner_calibration (21, FR-D) and reported metrics
    from outer_evaluation only. Runs GPU-resource-classed (FR-C) even though this environment
    has no GPU - see src.models.training_loop's device-agnostic training loop."""
    symbol = params["symbol"]
    fold_artifact_id = params["fold_artifact_id"]
    feature_artifact_id = params["feature_artifact_id"]
    stage = params.get("stage", "smoke")
    config_revision_id = params.get("config_revision_id")

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            run_cnn_gru_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("cnn-gru training started", symbol=symbol, stage=stage,
                    fold_artifact_id=fold_artifact_id, feature_artifact_id=feature_artifact_id)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        try:
            try:
                cfg = _load_root_config(config_revision_id, session)
                sequence_length = params.get("sequence_length") or cfg.dataset.primary_sequence_length
                # Milestone 8: stage="frozen_candidate" trains on a final-fold artifact, which
                # publishes FINAL_FOLD_DEFINITION_FILENAME instead of FOLD_DEFINITION_FILENAME
                # (src.final_test.final_fold) - decided here, from `stage` alone, so the public
                # CNNGRUJobRequest schema never needs a dedicated field for this.
                fold_definition_filename = (
                    FINAL_FOLD_DEFINITION_FILENAME if stage == "frozen_candidate"
                    else FOLD_DEFINITION_FILENAME
                )
                result = run_cnn_gru_experiment(
                    symbol, fold_artifact_id, feature_artifact_id, cfg.labels.class_order,
                    sequence_length, cfg.model.model_dump(), cfg.training.model_dump(), stage,
                    reject_sequences_with_invalid_candles=cfg.dataset.reject_sequences_with_invalid_candles,
                    config_revision_id=config_revision_id,
                    code_version=code_version_for("run_cnn_gru"),
                    run_id=job_id, fold_definition_filename=fold_definition_filename,
                )
            except (IncompatibleAssemblyError, InsufficientTrainingDataError, InvalidStageError,
                    InsufficientSeedsError, CNNGRUArtifactValidationError, TemperatureFitError,
                    ValueError) as exc:
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("cnn-gru training failed", error=str(exc), error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = result.artifact_id
        job.current_stage = "done"
        session.commit()
        logger.info("cnn-gru training succeeded", artifact_id=result.artifact_id,
                    stage=stage, variants=list(result.seed_runs.keys()),
                    reused_existing=result.reused_existing)
    finally:
        session.close()


@huey.task()
def ingest_funding_task(job_id: str, params: dict) -> None:
    """Milestone 7: HistoricalFundingRateDownloader. Genuinely historical funding data
    (Binance's public funding-rate history endpoint), never a prediction (systemplan.txt
    explicitly excludes funding-rate prediction from V1) - this is what lets the backtester
    report funding cost as "historically observed" instead of a conservative allowance."""
    symbol = params["symbol"]
    start_ms = int(params["start_ms"])
    end_ms = int(params["end_ms"])

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            ingest_funding_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("funding ingestion started", symbol=symbol, start_ms=start_ms, end_ms=end_ms)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        try:
            try:
                result = build_funding_history(
                    symbol, start_ms, end_ms, code_version=code_version_for("ingest_funding"),
                    run_id=job_id,
                )
            except (FundingDownloadError, FundingNormalizationError,
                    InsufficientFundingCoverageError, FundingArtifactValidationError) as exc:
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("funding ingestion failed", error=str(exc), error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = result.artifact_id
        job.current_stage = "done"
        session.commit()
        logger.info("funding ingestion succeeded", artifact_id=result.artifact_id,
                    row_count=result.row_count, reused_existing=result.reused_existing)
    finally:
        session.close()


@huey.task()
def run_backtest_task(job_id: str, params: dict) -> None:
    """Milestone 7: BacktestRunner. Fits the EV policy on inner_calibration and runs the
    ExecutionSimulator on outer_evaluation across the full cost x latency scenario matrix
    (24.7, 17.2), with an explicit cost-provenance tag (FR-F) on every scenario."""
    symbol = params["symbol"]
    cnn_gru_artifact_id = params["cnn_gru_artifact_id"]
    variant = params["variant"]
    seed = int(params["seed"])
    config_revision_id = params.get("config_revision_id")

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            run_backtest_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("backtest started", symbol=symbol, cnn_gru_artifact_id=cnn_gru_artifact_id,
                    variant=variant, seed=seed)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        def progress_cb(stage: str, current: int, total: int | None) -> None:
            job.current_stage = stage
            session.commit()
            logger.info("progress", stage=stage)

        try:
            try:
                cfg = _load_root_config(config_revision_id, session)
                result = run_backtest(
                    symbol, cnn_gru_artifact_id, variant, seed, cfg.costs.model_dump(),
                    {k: v.model_dump() for k, v in cfg.backtest.cost_scenario_values.items()},
                    cfg.backtest.latency_scenarios_ms,
                    code_version=code_version_for("run_backtest"), run_id=job_id,
                    progress_cb=progress_cb,
                )
            except (CheckpointNotFoundError, IncompatibleAssemblyError, InsufficientOuterDataError,
                    BacktestArtifactValidationError, ValueError) as exc:
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("backtest failed", error=str(exc), error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = result.artifact_id
        job.current_stage = "done"
        session.commit()
        logger.info("backtest succeeded", artifact_id=result.artifact_id,
                    reused_existing=result.reused_existing)
    finally:
        session.close()


@huey.task()
def build_final_fold_task(job_id: str, params: dict) -> None:
    """Milestone 8: builds the frozen candidate's final fold (fit -> calibration_tail ->
    holdout, no outer_evaluation stage) from an EXISTING reference dev fold's already-sealed
    holdout bounds - see src.final_test.final_fold."""
    symbol = params["symbol"]
    reference_fold_artifact_id = params["reference_fold_artifact_id"]
    label_artifact_id = params["label_artifact_id"]
    config_revision_id = params.get("config_revision_id")

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            build_final_fold_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("final fold build started", symbol=symbol,
                    reference_fold_artifact_id=reference_fold_artifact_id)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        try:
            try:
                cfg = _load_root_config(config_revision_id, session)
                ref_dir = _dev_fold_artifact_dir(DATASETS_ROOT, symbol, reference_fold_artifact_id)
                ref_path = ref_dir / FOLD_DEFINITION_FILENAME
                if not ref_path.exists():
                    raise ValueError(
                        f"reference fold artifact {reference_fold_artifact_id} not found at {ref_dir}"
                    )
                fold_definition = json.loads(ref_path.read_text())
                final_fold_window = plan_final_fold_window(fold_definition, cfg.splits)
                result = build_final_fold(
                    symbol, final_fold_window, fold_definition["holdout_end_ms"], label_artifact_id,
                    embargo_candles=cfg.splits.strict_feature_embargo_candles,
                    minimum_warmup_candles=cfg.rolling.minimum_warmup_candles,
                    interval_ms=cfg.time.candle_interval_ms,
                    code_version=code_version_for("build_final_fold"), run_id=job_id,
                )
            except (MissingMonthDataError, SplitLeakageError, LabelTimeError,
                    IncompatibleArtifactsError, FoldArtifactValidationError, InsufficientDataError,
                    FileNotFoundError, ValueError) as exc:
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("final fold build failed", error=str(exc), error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = result["artifact_id"]
        job.current_stage = "done"
        session.commit()
        logger.info("final fold build succeeded", artifact_id=result["artifact_id"],
                    segment_counts=result["segment_counts"], reused_existing=result["reused_existing"])
    finally:
        session.close()


@huey.task()
def build_final_fold_features_task(job_id: str, params: dict) -> None:
    """Milestone 8: builds footprints + scalar features (through HOLDOUT candles, R-calibration/
    scaling still fit strictly on the final fold's own fit window) for the frozen candidate's
    final fold - see src.features.build.build_final_fold_features."""
    symbol = params["symbol"]
    reference_fold_artifact_id = params["reference_fold_artifact_id"]
    config_revision_id = params.get("config_revision_id")

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            build_final_fold_features_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("final fold feature build started", symbol=symbol,
                    reference_fold_artifact_id=reference_fold_artifact_id)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        def progress_cb(stage: str, current: int, total: int | None) -> None:
            job.current_stage = stage
            session.commit()
            logger.info("progress", stage=stage, current=current, total=total)

        try:
            try:
                cfg = _load_root_config(config_revision_id, session)
                ref_dir = _dev_fold_artifact_dir(DATASETS_ROOT, symbol, reference_fold_artifact_id)
                ref_path = ref_dir / FOLD_DEFINITION_FILENAME
                if not ref_path.exists():
                    raise ValueError(
                        f"reference fold artifact {reference_fold_artifact_id} not found at {ref_dir}"
                    )
                fold_definition = json.loads(ref_path.read_text())
                final_fold_window = plan_final_fold_window(fold_definition, cfg.splits)
                result = build_final_fold_features(
                    symbol, final_fold_window, fold_definition["holdout_end_ms"],
                    footprint_config=cfg.footprint.model_dump(),
                    rolling_config=cfg.rolling.model_dump(),
                    scalar_config=cfg.scalars.model_dump(),
                    code_version=code_version_for("build_final_fold_features"),
                    run_id=job_id, progress_cb=progress_cb,
                )
            except (MissingMonthDataError, InsufficientCalibrationDataError,
                    InsufficientScalingDataError, FootprintInvariantError,
                    FeatureArtifactValidationError, InsufficientDataError, ValueError) as exc:
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("final fold feature build failed", error=str(exc),
                             error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = result.artifact_id
        job.current_stage = "done"
        session.commit()
        logger.info("final fold feature build succeeded", artifact_id=result.artifact_id,
                    reused_existing=result.reused_existing)
    finally:
        session.close()


def _record_final_test_attempt(session, study_generation_id: str, *, attempt: int, job_id: str,
                                outcome: str, usable_result: bool, failure_reason: str | None,
                                report_path: str | None) -> None:
    """Appends one entry to StudyGeneration.attempts - the single source of truth the API layer
    reads to decide whether a new attempt may ever be submitted (external review's governance
    fix: outcome/usable_result are always SYSTEM-recorded here, never asserted by a human
    caller). Called for every terminal outcome - success, operational failure, or a failure that
    already exposed a usable result - never only on success. Idempotent per (study_generation_id,
    attempt): a second call for an attempt number already recorded is a silent no-op, so this is
    safe to call defensively from more than one place (e.g. the normal task-completion path AND
    a submit_job_internal dedup-reuse backfill) without ever double-recording or overwriting an
    already-authoritative entry."""
    from webapp.backend.app.models import StudyGeneration

    study_generation = session.get(StudyGeneration, study_generation_id)
    if study_generation is None:
        return
    if any(a["attempt"] == attempt for a in study_generation.attempts):
        return
    study_generation.attempts = [
        *study_generation.attempts,
        {
            "attempt": attempt, "job_id": job_id, "outcome": outcome,
            "usable_result": usable_result, "failure_reason": failure_reason,
            "report_path": report_path, "recorded_at": _utcnow().isoformat(),
        },
    ]
    session.commit()


@huey.task()
def run_final_test_task(job_id: str, params: dict) -> None:
    """Milestone 8: the single-use frozen final test. The single-use gate itself is enforced by
    the API layer (webapp.backend.app.main) BEFORE this task is ever submitted - this function
    always runs once dispatched, and records the ACTUAL outcome (success / operational failure /
    failure-with-usable-result) on the StudyGeneration row via _record_final_test_attempt for
    every terminal state, not only success. A rerun is never granted by a human-supplied
    justification - only by this function having genuinely recorded OPERATIONAL_FAILURE with
    usable_result=False for the prior attempt."""
    symbol = params["symbol"]
    study_generation_id = params["study_generation_id"]
    attempt = int(params["attempt"])

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            run_final_test_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("final test started", symbol=symbol, study_generation_id=study_generation_id,
                    attempt=attempt)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        def progress_cb(stage: str, current: int, total: int | None) -> None:
            job.current_stage = stage
            session.commit()
            logger.info("progress", stage=stage)

        try:
            try:
                report = run_final_test(
                    symbol, study_generation_id, attempt=attempt,
                    code_version=code_version_for("run_final_test"),
                    run_id=job_id, progress_cb=progress_cb,
                )
            except FreezeValidationError as exc:
                # Failed strictly BEFORE HOLDOUT was ever touched (the frozen record itself
                # could not be loaded/validated) - the one genuine, retriable operational
                # failure category.
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("final test failed (operational, retriable)", error=str(exc),
                             error_type=type(exc).__name__)
                _record_final_test_attempt(
                    session, study_generation_id, attempt=attempt, job_id=job_id,
                    outcome="OPERATIONAL_FAILURE", usable_result=False,
                    failure_reason=str(exc), report_path=None,
                )
                return
            except Exception as exc:  # noqa: BLE001 - HoldoutResultExposedError or anything
                # unrecognized - conservatively treated as having exposed a usable result
                # (never assume a failure past HOLDOUT access was harmless).
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("final test failed (usable result exposed, NOT retriable)",
                             error=str(exc), error_type=type(exc).__name__)
                _record_final_test_attempt(
                    session, study_generation_id, attempt=attempt, job_id=job_id,
                    outcome="FAILURE_WITH_USABLE_RESULT", usable_result=True,
                    failure_reason=str(exc), report_path=None,
                )
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = f"{study_generation_id}-attempt{attempt}"
        job.current_stage = "done"
        session.commit()

        report_path = str(final_test_artifact_dir(REPORTS_ROOT, symbol, study_generation_id, attempt)
                           / FINAL_TEST_REPORT_FILENAME)
        _record_final_test_attempt(
            session, study_generation_id, attempt=attempt, job_id=job_id,
            outcome="SUCCESS", usable_result=True, failure_reason=None, report_path=report_path,
        )

        logger.info("final test succeeded", study_generation_id=study_generation_id,
                    n_trades=report.get("n_trades"))
    finally:
        session.close()


@huey.task()
def run_paper_trading_task(job_id: str, params: dict) -> None:
    """Milestone 9: the live paper-trading collector - long-running (runs until cancelled),
    "LIVE"-resource-classed (concurrency 1, FR-C). Runs the async collector loop via
    asyncio.run(...) directly inside this Huey task rather than a supervised child process like
    training uses - there is no GPU memory to clean up here, so that extra process-management
    complexity isn't justified.

    The ONLY configuration input is a frozen study_generation_id (checkpoint, temperature, EV
    policy, cost/latency assumptions, feature/label versions, sequence length - all loaded
    verbatim from src.final_test.freeze.load_study_generation's frozen_decisions). This proves
    paper trading evaluates the exact configuration intended for deployment.

    Recovery: if this job is later found STALE (worker died mid-run), reconcile_stale_jobs()
    simply re-enqueues it via the same generic path every other job type uses - no special
    branch is needed, because build_initial_state (via src.live.state_reconstruction.
    reconstruct_warm_state) ALWAYS rebuilds candle/feature state fresh from REST-backfilled
    history regardless of how it was invoked ("recovery IS warmup, triggered by a different
    event"), and this function itself restores any open paper position from the durable
    PaperTradingState checkpoint row before starting the collector."""
    import asyncio
    import dataclasses
    from pathlib import Path

    from src.common.paths import REPORTS_ROOT
    from src.final_test.freeze import FreezeValidationError, load_study_generation
    from src.live.collector import run_collector
    from src.live.ev_decision import load_frozen_label_config
    from src.live.reconciliation import append_resolved_trade
    from webapp.backend.app.models import PAPER_TRADING_RECENT_TRADES_LIMIT, PaperTradingState

    symbol = params["symbol"]
    study_generation_id = params["study_generation_id"]

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            run_paper_trading_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("paper trading collector started", symbol=symbol,
                    study_generation_id=study_generation_id)

        try:
            study_generation = load_study_generation(symbol, study_generation_id)
        except FreezeValidationError as exc:
            job.state = "FAILED"
            job.error_message = str(exc)
            job.finished_at = _utcnow()
            session.commit()
            logger.error("paper trading failed to load frozen study generation", error=str(exc))
            return

        frozen_decisions = study_generation["frozen_decisions"]
        label_config = load_frozen_label_config(symbol, frozen_decisions["label_artifact_id"])
        ledger_path = (REPORTS_ROOT / "paper_trading" / f"symbol={symbol}"
                       / f"job={job_id}" / "trade_ledger.jsonl")

        state_row = session.get(PaperTradingState, job_id)
        resume_open_position = None
        if state_row is None:
            state_row = PaperTradingState(
                job_id=job_id, symbol=symbol, study_generation_id=study_generation_id,
                trade_ledger_path=str(ledger_path),
            )
            session.add(state_row)
            session.commit()
        else:
            resume_open_position = state_row.open_position

        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        async def checkpoint_cb(collector_state) -> None:
            session.refresh(job)
            job.heartbeat_at = _utcnow()
            job.current_stage = "running"
            row = session.get(PaperTradingState, job_id)
            row.last_processed_agg_trade_id = collector_state.last_processed_agg_trade_id
            row.next_expected_candle_start_ms = (
                collector_state.accumulator.next_expected_candle_start_ms)
            open_position = collector_state.position_tracker._open_position
            row.open_position = dataclasses.asdict(open_position) if open_position else None
            row.drift_snapshot = collector_state.drift_monitor.snapshot()
            row.last_decision = (dataclasses.asdict(collector_state.last_decision)
                                  if collector_state.last_decision else None)
            row.updated_at = _utcnow()
            session.commit()
            logger.info("checkpoint", last_processed_agg_trade_id=row.last_processed_agg_trade_id,
                        has_open_position=open_position is not None)

        async def cancel_cb() -> bool:
            session.refresh(job)
            return job.state == "CANCEL_REQUESTED"

        async def trade_cb(resolved_trade) -> None:
            append_resolved_trade(ledger_path, resolved_trade)
            row = session.get(PaperTradingState, job_id)
            recent = [*row.recent_trades, dataclasses.asdict(resolved_trade)]
            row.recent_trades = recent[-PAPER_TRADING_RECENT_TRADES_LIMIT:]
            session.commit()
            logger.info("trade resolved", net_bps=resolved_trade.net_bps,
                        direction=resolved_trade.direction)

        try:
            try:
                asyncio.run(run_collector(
                    symbol, frozen_decisions, label_config,
                    checkpoint_cb=checkpoint_cb, cancel_cb=cancel_cb, trade_cb=trade_cb,
                    resume_open_position=resume_open_position,
                ))
            except Exception as exc:  # noqa: BLE001 - an unrecoverable collector error must
                # still leave an honest FAILED state rather than crashing the worker silently.
                session.refresh(job)
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("paper trading collector crashed", error=str(exc),
                             error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        job.state = "CANCELLED"
        job.finished_at = _utcnow()
        job.current_stage = "stopped"
        session.commit()
        logger.info("paper trading collector stopped (cancelled)")
    finally:
        session.close()


@huey.task()
def run_interpretability_task(job_id: str, params: dict) -> None:
    """Post-Milestone-9 follow-up: ablation importance + partial dependence against an
    already-trained CNN-GRU checkpoint's real outer-evaluation segment - inference only, no
    training, CPU-classed."""
    symbol = params["symbol"]
    fold_artifact_id = params["fold_artifact_id"]
    feature_artifact_id = params["feature_artifact_id"]
    cnn_gru_artifact_id = params["cnn_gru_artifact_id"]
    variant = params["variant"]
    seed = int(params["seed"])
    sequence_length = int(params["sequence_length"])
    config_revision_id = params.get("config_revision_id")

    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return
        if not _has_resource_slot(session, job.resource_class):
            run_interpretability_task.schedule(args=(job_id, params), delay=5)
            return

        job.state = "RUNNING"
        job.worker_id = WORKER_ID
        job.process_id = os.getpid()
        job.started_at = _utcnow()
        job.heartbeat_at = _utcnow()
        job.log_path = str(settings.log_dir / f"{job_id}.jsonl")
        session.commit()

        logger = JobLogger(job.log_path)
        logger.info("interpretability run started", symbol=symbol,
                    cnn_gru_artifact_id=cnn_gru_artifact_id, variant=variant, seed=seed)
        heartbeat = HeartbeatPinger(job_id)
        heartbeat.start()

        def progress_cb(stage: str, current: int, total: int | None) -> None:
            job.current_stage = stage
            session.commit()
            logger.info("progress", stage=stage)

        try:
            try:
                from src.interpretability.build import run_interpretability

                cfg = _load_root_config(config_revision_id, session)
                result = run_interpretability(
                    symbol, fold_artifact_id, feature_artifact_id, cnn_gru_artifact_id, variant,
                    seed, sequence_length, cfg.labels.class_order,
                    code_version=code_version_for("run_interpretability"),
                    run_id=job_id, progress_cb=progress_cb,
                )
            except (IncompatibleAssemblyError, CheckpointNotFoundError, ValueError) as exc:
                job.state = "FAILED"
                job.error_message = str(exc)
                job.finished_at = _utcnow()
                session.commit()
                logger.error("interpretability run failed", error=str(exc),
                             error_type=type(exc).__name__)
                return
        finally:
            heartbeat.stop()

        session.refresh(job)
        if job.state == "CANCEL_REQUESTED":
            job.state = "CANCELLED"
            job.finished_at = _utcnow()
            session.commit()
            return

        job.state = "SUCCEEDED"
        job.finished_at = _utcnow()
        job.output_version = result["artifact_id"]
        job.current_stage = "done"
        session.commit()
        logger.info("interpretability run succeeded", artifact_id=result["artifact_id"],
                    n_outer_samples=result["n_outer_samples"])
    finally:
        session.close()


# Every task function here follows the (job_id: str, params: dict) signature so that
# reconciliation can re-enqueue a STALE job generically, without job-type-specific code -
# a bug in an earlier version of this function hardcoded dummy_job here, which would have
# silently broken recovery for every other job type.
TASK_DISPATCH = {
    "dummy_job": dummy_job,
    "ingest_month": ingest_month_task,
    "build_candles": build_candles_task,
    "rebuild_enrichment_cache": rebuild_enrichment_cache_task,
    "build_fold_features": build_fold_features_task,
    "check_prefix_invariance": check_prefix_invariance_task,
    "build_labels": build_labels_task,
    "build_purged_folds": build_purged_folds_task,
    "run_baselines": run_baselines_task,
    "run_cnn_gru": run_cnn_gru_task,
    "ingest_funding": ingest_funding_task,
    "run_backtest": run_backtest_task,
    "build_final_fold": build_final_fold_task,
    "build_final_fold_features": build_final_fold_features_task,
    "run_final_test": run_final_test_task,
    "run_paper_trading": run_paper_trading_task,
    "run_interpretability": run_interpretability_task,
}


def _is_definitely_complete(job: Job) -> bool:
    """Best-effort short-circuit so a STALE job with confirmed-durable output is marked
    SUCCEEDED instead of blindly re-run. Job types without a cheap completion check (e.g.
    ingest_month, whose real completion signal is the atomically-published Bronze partition
    plus manifest - more expensive to probe generically) fall through to a full re-run, which
    is always correct here since every task in TASK_DISPATCH is safe to retry from scratch."""
    if job.job_type == "dummy_job":
        return os.path.exists(_marker_path(job.id))
    return False


def succeeded_output_still_valid(job: Job) -> bool:
    """FR-C: a previously-SUCCEEDED job may only satisfy a new identical submission if the
    artifact it produced still exists on disk. Without this check, deleting an artifact and
    resubmitting the same job returns the stale SUCCEEDED row and nothing is rebuilt (observed
    in practice after wiping data/features during the Milestone 3 artifact-layout migration).
    Job types whose output location isn't cheaply derivable default to True (reuse), which is
    the pre-existing behavior for them."""
    from pathlib import Path as _Path

    from src.common.artifacts import verify_bundle

    params = job.params or {}
    if job.job_type == "build_fold_features":
        # Hash-verified, not just exists() (Milestone 4 review, blocking fix 4).
        ov = job.output_version or ""
        return verify_bundle(artifact_dir(FEATURES_ROOT, params.get("symbol", ""), ov), ov)
    if job.job_type == "build_labels":
        from src.labels.build import label_artifact_dir
        ov = job.output_version or ""
        return verify_bundle(label_artifact_dir(LABELS_ROOT, params.get("symbol", ""), ov), ov)
    if job.job_type == "build_purged_folds":
        from src.labels.purged_folds import fold_artifact_dir
        ov = job.output_version or ""
        return verify_bundle(fold_artifact_dir(DATASETS_ROOT, params.get("symbol", ""), ov), ov)
    if job.job_type == "run_baselines":
        from src.models.baselines import experiment_artifact_dir
        from src.common.paths import REPORTS_ROOT
        ov = job.output_version or ""
        return verify_bundle(experiment_artifact_dir(REPORTS_ROOT, params.get("symbol", ""), ov), ov)
    if job.job_type == "run_cnn_gru":
        from src.models.cnn_gru_trainer import cnn_gru_artifact_dir
        from src.common.paths import REPORTS_ROOT
        ov = job.output_version or ""
        return verify_bundle(cnn_gru_artifact_dir(REPORTS_ROOT, params.get("symbol", ""), ov), ov)
    if job.job_type == "ingest_funding":
        from src.funding.manifest import funding_artifact_dir
        from src.common.paths import FUNDING_ROOT
        ov = job.output_version or ""
        return verify_bundle(funding_artifact_dir(FUNDING_ROOT, params.get("symbol", ""), ov), ov)
    if job.job_type == "run_backtest":
        from src.backtest.backtest_runner import backtest_artifact_dir
        from src.common.paths import REPORTS_ROOT
        ov = job.output_version or ""
        return verify_bundle(backtest_artifact_dir(REPORTS_ROOT, params.get("symbol", ""), ov), ov)
    if job.job_type == "build_final_fold":
        from src.final_test.final_fold import final_fold_artifact_dir
        ov = job.output_version or ""
        return verify_bundle(final_fold_artifact_dir(DATASETS_ROOT, params.get("symbol", ""), ov), ov)
    if job.job_type == "build_final_fold_features":
        ov = job.output_version or ""
        return verify_bundle(artifact_dir(FEATURES_ROOT, params.get("symbol", ""), ov), ov)
    if job.job_type == "run_final_test":
        # output_version is "{study_generation_id}-attempt{N}" (see final_test_artifact_dir's
        # docstring - this artifact type is keyed by attempt, not just study_generation_id).
        # Local import (matching every other branch in this function): a name imported locally
        # anywhere in a function makes Python treat it as local for the WHOLE function body, so
        # the module-level REPORTS_ROOT import is shadowed here regardless of which branch runs.
        from src.common.paths import REPORTS_ROOT
        ov = job.output_version or ""
        path = REPORTS_ROOT / "final_tests" / f"symbol={params.get('symbol', '')}" / f"artifact={ov}"
        return verify_bundle(path, ov)
    if job.job_type == "run_interpretability":
        # Local import (matching run_final_test's branch above): a name imported locally
        # anywhere in this function is local for the WHOLE function body, so the module-level
        # REPORTS_ROOT import is shadowed here regardless of which branch actually runs.
        from src.common.paths import REPORTS_ROOT
        from src.interpretability.build import interpretability_artifact_dir
        ov = job.output_version or ""
        return verify_bundle(interpretability_artifact_dir(REPORTS_ROOT, params.get("symbol", ""), ov), ov)
    if job.job_type in ("build_candles", "rebuild_enrichment_cache"):
        # both store the published artifact's absolute path as output_version
        return bool(job.output_version) and _Path(job.output_version).exists()
    if job.job_type == "ingest_month":
        from src.ingestion.ingest import bronze_partition_dir
        from src.common.paths import BRONZE_ROOT
        try:
            path = bronze_partition_dir(BRONZE_ROOT, params["symbol"],
                                         int(params["year"]), int(params["month"])) / "part-000.parquet"
            return path.exists()
        except (KeyError, ValueError):
            return False
    return True


def reconcile_stale_jobs() -> list[str]:
    """Run at worker/API startup (and periodically): promote heartbeat-expired RUNNING jobs
    to STALE, then resolve each STALE job by checking for completed output (FR-C).
    Returns the ids of jobs that were touched, for logging/tests.
    """
    session = SessionLocal()
    touched: list[str] = []
    try:
        stale_cutoff = _utcnow() - dt.timedelta(seconds=settings.heartbeat_stale_seconds)
        running = session.query(Job).filter(Job.state == "RUNNING").all()
        for job in running:
            if job.heartbeat_at is None or job.heartbeat_at < stale_cutoff:
                job.state = "STALE"
                touched.append(job.id)
        session.commit()

        stale_jobs = session.query(Job).filter(Job.state == "STALE").all()
        for job in stale_jobs:
            if job.job_type == "run_final_test":
                # A stale run_final_test job must NEVER be silently auto-requeued like every
                # other (safe-to-retry, content-addressed) job type - the worker died with no
                # chance to record an outcome itself, so this reconciler records one
                # conservatively (FR-E governance fix), using the last progress checkpoint the
                # dead worker reached (job.current_stage, updated by run_final_test's own
                # progress_cb at every report_stage(...) call) as the only durable signal of how
                # far it got. Only a crash strictly before HOLDOUT was ever touched
                # ("loading_study_generation", or never started) is a genuine, retriable
                # operational failure; anything else is conservatively usable_result=True.
                params = job.params or {}
                safe_stage = job.current_stage in (None, "loading_study_generation")
                outcome = "OPERATIONAL_FAILURE" if safe_stage else "FAILURE_WITH_USABLE_RESULT"
                job.state = "FAILED"
                job.error_message = f"worker died (STALE) at stage={job.current_stage!r}"
                job.finished_at = _utcnow()
                study_generation_id = params.get("study_generation_id")
                if study_generation_id is not None:
                    _record_final_test_attempt(
                        session, study_generation_id, attempt=int(params.get("attempt", 1)),
                        job_id=job.id, outcome=outcome, usable_result=not safe_stage,
                        failure_reason=job.error_message, report_path=None,
                    )
            elif _is_definitely_complete(job):
                job.state = "SUCCEEDED"
                job.finished_at = job.finished_at or _utcnow()
            else:
                # A stale run_paper_trading job (the worker died mid-collector) deliberately
                # falls through to this same generic path, unlike run_final_test above - no
                # special-case branch is needed. run_paper_trading_task's own body already
                # rebuilds candle/feature state from scratch via reconstruct_warm_state on every
                # invocation ("recovery IS warmup"), and restores any open paper position from
                # the durable PaperTradingState checkpoint row before starting the collector, so
                # a plain requeue-and-rerun is already the correct recovery action.
                job.state = "QUEUED"
                job.heartbeat_at = None
                job.worker_id = None
                job.process_id = None
                task_fn = TASK_DISPATCH.get(job.job_type)
                if task_fn is not None:
                    task_fn(job.id, job.params or {})  # re-enqueue via huey
                else:
                    job.state = "FAILED"
                    job.error_message = f"no task registered for job_type={job.job_type!r}"
            if job.id not in touched:
                touched.append(job.id)
        session.commit()
    finally:
        session.close()
    return touched


@huey.periodic_task(crontab(minute="*"))
def periodic_reconcile_stale_jobs() -> None:
    """Belt-and-suspenders: reconcile_stale_jobs() is also called explicitly at API/worker
    startup; this periodic task catches staleness that develops during a long-running process.
    """
    reconcile_stale_jobs()
