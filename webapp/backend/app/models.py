"""SQLAlchemy models for the application-metadata database (FR-C).

This DB is deliberately separate from the Huey queue's own SQLite file: Huey owns task
scheduling/delivery, this DB owns the durable job state machine, config revisions, and
everything the UI needs to query.
"""
from __future__ import annotations

import datetime as dt
import uuid

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from webapp.backend.app.db import Base

# Job state machine (FR-C). Transitions:
#   QUEUED -> RUNNING -> SUCCEEDED
#                     -> FAILED
#                     -> CANCEL_REQUESTED -> CANCELLED
#   RUNNING (heartbeat expired, worker restarted) -> STALE -> SUCCEEDED | QUEUED | FAILED
JOB_STATES = ("QUEUED", "RUNNING", "CANCEL_REQUESTED", "CANCELLED", "SUCCEEDED", "FAILED", "STALE")

# Only these states count as "actively holding" an idempotency/artifact lock.
ACTIVE_JOB_STATES = ("QUEUED", "RUNNING", "CANCEL_REQUESTED", "STALE")

CONFIG_STATES = ("draft", "committed")

# Milestone 8 / FR-E, external-review governance fix: a final-test attempt's outcome, recorded
# by the SYSTEM (never asserted by a human caller). Only "OPERATIONAL_FAILURE" is retriable - a
# human-supplied justification string is never sufficient on its own (that was the bug this
# fixes: any "reopen_reason" used to be accepted regardless of what the previous attempt
# actually was, including a fully successful run).
#   SUCCESS                  - a real report was published; permanently closes the generation.
#   FAILURE_WITH_USABLE_RESULT - failed at or after HOLDOUT access (HoldoutResultExposedError,
#                                or a STALE job with a computed-but-unpublished staging trace);
#                                treated exactly like SUCCESS - permanently closes.
#   OPERATIONAL_FAILURE      - failed strictly BEFORE HOLDOUT was ever touched (e.g. the frozen
#                                study_generation.json could not even be loaded); the only
#                                outcome that leaves a study generation open to another attempt.
FINAL_TEST_OUTCOMES = ("SUCCESS", "FAILURE_WITH_USABLE_RESULT", "OPERATIONAL_FAILURE")


def _uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> dt.datetime:
    # Naive UTC: SQLite has no native tz-aware datetime type, and SQLAlchemy silently
    # returns naive datetimes on read-back, so every value in this DB is naive UTC by
    # convention (comparisons elsewhere must not mix in tz-aware datetimes).
    return dt.datetime.utcnow()


class ConfigRevision(Base):
    """A named config's revision history. Only the latest revision of a name may be a
    draft; once committed a revision is immutable (FR-C) and editing creates revision+1.
    """
    __tablename__ = "config_revisions"
    __table_args__ = (UniqueConstraint("name", "revision", name="uq_config_name_revision"),)

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String, index=True)
    revision: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String, default="draft")  # draft | committed
    content_yaml: Mapped[str] = mapped_column(String)
    content_hash: Mapped[str] = mapped_column(String, index=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_utcnow)
    committed_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=_uuid)
    job_type: Mapped[str] = mapped_column(String, index=True)
    resource_class: Mapped[str] = mapped_column(String, index=True)  # IO | CPU | GPU | LIVE
    state: Mapped[str] = mapped_column(String, default="QUEUED", index=True)

    # Identity used for idempotency / one-writer-per-artifact-version (FR-C).
    idempotency_key: Mapped[str] = mapped_column(String, index=True)

    config_revision_id: Mapped[str | None] = mapped_column(
        ForeignKey("config_revisions.id"), nullable=True
    )
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    output_version: Mapped[str | None] = mapped_column(String, nullable=True)

    worker_id: Mapped[str | None] = mapped_column(String, nullable=True)
    process_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    heartbeat_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)
    started_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)

    current_stage: Mapped[str | None] = mapped_column(String, nullable=True)
    progress_current: Mapped[int] = mapped_column(Integer, default=0)
    progress_total: Mapped[int] = mapped_column(Integer, default=0)
    last_checkpoint: Mapped[str | None] = mapped_column(String, nullable=True)

    log_path: Mapped[str | None] = mapped_column(String, nullable=True)
    error_message: Mapped[str | None] = mapped_column(String, nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_utcnow)

    config_revision: Mapped["ConfigRevision | None"] = relationship()


class StudyGeneration(Base):
    """Mutable governance state for a Milestone 8 study generation (FR-E). The immutable
    content-addressed record of WHAT was frozen lives in study_generation.json
    (src.final_test.freeze) - this table only tracks final-test attempt history, exactly like
    ConfigRevision tracks draft/committed status separately from the config content itself.

    `attempts` is the SINGLE SOURCE OF TRUTH for single-use governance - there is deliberately
    no separate `status`/`final_test_run_count`/`reopen_history` field to keep in sync (a prior
    design had exactly that redundancy, and its gate trusted a human-supplied justification
    string instead of the actual previous outcome - the external review's blocking finding).
    Each entry: {"attempt": int, "job_id": str, "outcome": one of FINAL_TEST_OUTCOMES,
    "usable_result": bool, "failure_reason": str | None, "report_path": str | None,
    "recorded_at": iso-timestamp}. Eligibility for a new attempt is ALWAYS computed fresh from
    `attempts[-1]` at request time (webapp.backend.app.main.submit_final_test_run) - never
    cached."""
    __tablename__ = "study_generations"

    id: Mapped[str] = mapped_column(String, primary_key=True)  # = study_generation_id (content hash)
    symbol: Mapped[str] = mapped_column(String, index=True)
    report_path: Mapped[str] = mapped_column(String)
    frozen_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_utcnow)
    attempts: Mapped[list] = mapped_column(JSON, default=list)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_utcnow)


# Milestone 9: how many of the most recent resolved trades to keep inline in this row for
# dashboard display. The FULL trade history is durably persisted separately, as an append-only
# JSONL ledger file (src.live.reconciliation.append_resolved_trade/load_resolved_trades) keyed
# by job_id - this bound only limits what's cheap to show in one API response, never what's
# retained for reconciliation reporting.
PAPER_TRADING_RECENT_TRADES_LIMIT = 200


class PaperTradingState(Base):
    """Milestone 9's live paper-trading checkpoint - deliberately the FIRST genuinely mutable,
    non-content-addressed store in this project. Every other artifact table (ConfigRevision,
    StudyGeneration) either IS immutable once committed/frozen, or tracks governance state
    layered on top of an immutable content-addressed record; a live collector's current state
    has no fixed "inputs" to hash against, so there is nothing to content-address here.

    One row per job_id. Candle/feature state itself is NEVER persisted here - it is always
    cheaply reconstructible from scratch via src.live.state_reconstruction.reconstruct_warm_state
    (recovery IS warmup, per that module's docstring), so persisting it durably would be pure
    redundancy. Only genuinely non-recomputable bookkeeping lives here: the open paper position
    (if any - the one thing a restart cannot silently recompute) and small,
    dashboard-oriented summaries."""
    __tablename__ = "paper_trading_states"

    job_id: Mapped[str] = mapped_column(String, primary_key=True)
    symbol: Mapped[str] = mapped_column(String, index=True)
    study_generation_id: Mapped[str] = mapped_column(String, index=True)
    trade_ledger_path: Mapped[str] = mapped_column(String)

    last_processed_agg_trade_id: Mapped[int] = mapped_column(Integer, default=-1)
    next_expected_candle_start_ms: Mapped[int] = mapped_column(Integer, default=0)
    open_position: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    recent_trades: Mapped[list] = mapped_column(JSON, default=list)
    drift_snapshot: Mapped[dict] = mapped_column(JSON, default=dict)
    last_decision: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    updated_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_utcnow)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=_utcnow)
