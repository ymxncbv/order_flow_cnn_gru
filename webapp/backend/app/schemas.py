from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, ConfigDict, Field


class ConfigCreateRequest(BaseModel):
    name: str
    content_yaml: str


class ConfigRevisionOut(BaseModel):
    id: str
    name: str
    revision: int
    status: str
    content_hash: str
    created_at: dt.datetime
    committed_at: dt.datetime | None

    model_config = {"from_attributes": True}


class JobSubmitRequest(BaseModel):
    job_type: str
    params: dict = {}
    config_revision_id: str | None = None


class JobOut(BaseModel):
    id: str
    job_type: str
    resource_class: str
    state: str
    idempotency_key: str
    output_version: str | None
    current_stage: str | None
    progress_current: int
    progress_total: int
    error_message: str | None
    created_at: dt.datetime
    started_at: dt.datetime | None
    finished_at: dt.datetime | None
    heartbeat_at: dt.datetime | None

    model_config = {"from_attributes": True}


class LogLine(BaseModel):
    ts: str
    level: str
    message: str


class TierUsageOut(BaseModel):
    tier: str
    bytes_used: int
    permanent: bool


class StorageReportOut(BaseModel):
    tiers: list[TierUsageOut]
    free_bytes: int
    total_bytes: int
    used_bytes: int
    safety_reserve_bytes: int


class IngestMonthRangeRequest(BaseModel):
    symbol: str = "BTCUSDT"
    start_year: int
    start_month: int
    end_year: int
    end_month: int


class ManifestOut(BaseModel):
    source_url: str
    filename: str
    symbol: str
    market: str
    data_type: str
    year: int
    month: int
    download_time_utc: str
    file_size_bytes: int
    expected_sha256: str
    actual_sha256: str
    checksum_valid: bool
    parser_version: str
    data_version: str
    parse_status: str
    validation_status: str
    source_data_row_count: int
    bronze_row_count: int
    exact_duplicate_count: int
    conflicting_duplicate_count: int
    bronze_artifact_sha256: str
    bronze_schema_hash: str
    source_row_order_preserved: bool
    source_checksum_text: str
    minimum_timestamp_ms: int
    maximum_timestamp_ms: int
    minimum_agg_trade_id: int
    maximum_agg_trade_id: int
    header_was_present: bool
    bronze_partition_path: str
    expected_min_timestamp_check: str | None
    error_message: str | None


class CandleReportOut(BaseModel):
    symbol: str
    year: int
    month: int
    coverage_start_ms: int
    candle_table_path: str
    input_row_count: int
    canonical_row_count: int
    exact_duplicates_collapsed: int
    conflicting_duplicate_count: int
    total_candle_slots: int
    valid_candle_count: int
    invalid_candle_count: int
    invalid_reason_counts: dict[str, int]
    invariant_violations: list[str]


class FoldWindowOut(BaseModel):
    fold_id: int
    fit_start_ms: int
    fit_end_ms: int
    inner_calibration_start_ms: int
    inner_calibration_end_ms: int
    outer_evaluation_start_ms: int
    outer_evaluation_end_ms: int


class WindowPlanOut(BaseModel):
    symbol: str
    earliest_available_ms: int
    latest_available_ms: int
    holdout_start_ms: int
    holdout_end_ms: int
    folds: list[FoldWindowOut]
    insufficient_data_reason: str | None


class FeatureBuildJobRequest(BaseModel):
    symbol: str = "BTCUSDT"
    fold_id: int
    config_revision_id: str | None = None


class FeatureReportOut(BaseModel):
    symbol: str
    fold_id: int
    artifact_id: str
    feature_version: str
    code_version: str
    candle_count: int
    fold_window: FoldWindowOut
    input_hashes: dict
    grid_calibration: dict
    scaler: dict


class PrefixInvarianceJobRequest(BaseModel):
    symbol: str = "BTCUSDT"
    artifact_id: str


class PrefixInvarianceReportOut(BaseModel):
    cutoff_indices: list[int]
    passed: bool
    max_abs_diff_by_feature: dict[str, float]
    failing_features: list[str]
    error: str | None = None


class LabelBuildJobRequest(BaseModel):
    symbol: str = "BTCUSDT"
    config_revision_id: str | None = None


class LabelReportOut(BaseModel):
    symbol: str
    artifact_id: str
    code_version: str
    range_start_ms: int
    range_end_ms: int
    label_config: dict
    label_config_hash: str
    cost_components: dict | None = None
    cost_config_hash: str | None = None
    cost_provenance: str | None = None
    input_hashes: dict
    decision_candle_count: int
    valid_label_count: int
    same_ms_opposite_barrier_count: int


class PurgedFoldJobRequest(BaseModel):
    symbol: str = "BTCUSDT"
    fold_id: int
    label_artifact_id: str
    config_revision_id: str | None = None


class FoldReportOut(BaseModel):
    symbol: str
    artifact_id: str
    fold_id: int
    label_artifact_id: str
    label_config_hash: str
    fold_window: FoldWindowOut
    holdout_start_ms: int
    holdout_end_ms: int
    # FR-E redaction: exactly {total_rows, sealed} - never a validity/class split.
    holdout: dict
    holdout_governance: str
    embargo_candles: int
    minimum_warmup_candles: int
    code_version: str
    segment_counts: dict
    purged_counts: dict


class BaselineJobRequest(BaseModel):
    symbol: str = "BTCUSDT"
    fold_artifact_id: str
    feature_artifact_id: str
    config_revision_id: str | None = None


class BaselineReportOut(BaseModel):
    name: str
    kind: str
    seed: int | None
    outer_evaluation_metrics: dict
    training_history: list[dict] | None = None
    fit_row_count: int
    inner_row_count: int
    outer_row_count: int


class ExperimentReportOut(BaseModel):
    # NOTE: "model_config" is reserved by pydantic (BaseModel's own settings attribute), so the
    # experiment's neural-architecture config is exposed under the alias "model_config" while
    # the Python attribute is named model_config_used.
    model_config = ConfigDict(populate_by_name=True)

    symbol: str
    fold_id: int
    artifact_id: str
    fold_artifact_id: str
    feature_artifact_id: str
    class_order: list[str]
    model_config_used: dict = Field(alias="model_config")
    training_config: dict
    seed: int
    code_version: str
    segment_row_counts: dict
    baselines: list[BaselineReportOut]


class CNNGRUJobRequest(BaseModel):
    symbol: str = "BTCUSDT"
    fold_artifact_id: str
    feature_artifact_id: str
    sequence_length: int | None = None  # None -> config's dataset.primary_sequence_length
    stage: str = "smoke"
    config_revision_id: str | None = None


class CNNGRUEstimateRequest(BaseModel):
    stage: str = "smoke"
    sequence_length: int | None = None
    config_revision_id: str | None = None


class CNNGRUEstimateOut(BaseModel):
    stage: str
    seed_count: int
    variant_count: int
    total_training_runs: int
    max_epochs: int
    sequence_length: int
    estimated_checkpoint_bytes_per_run: int
    estimated_total_checkpoint_bytes: int
    gpu_available: bool


class SeedRunReportOut(BaseModel):
    seed: int
    derived_seed: int
    loss_variant: str
    best_epoch: int
    training_history: list[dict]
    temperature: float
    inner_calibration_metrics_raw: dict
    inner_calibration_metrics_calibrated: dict
    outer_evaluation_metrics_raw: dict
    outer_evaluation_metrics_calibrated: dict
    reproducibility_record: dict
    model_checksum: str
    checkpoint_filename: str


class CNNGRUReportOut(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    symbol: str
    fold_id: int
    artifact_id: str
    fold_artifact_id: str
    feature_artifact_id: str
    class_order: list[str]
    sequence_length: int
    reject_sequences_with_invalid_candles: bool
    stage: str
    model_config_used: dict = Field(alias="model_config")
    training_config: dict
    code_version: str
    segment_row_counts: dict
    seed_runs: dict[str, list[SeedRunReportOut]]
    aggregates: dict


class FundingIngestJobRequest(BaseModel):
    symbol: str = "BTCUSDT"
    start_ms: int
    end_ms: int


class FundingManifestOut(BaseModel):
    symbol: str
    artifact_id: str
    code_version: str
    range_start_ms: int
    range_end_ms: int
    row_count: int
    min_funding_time_ms: int | None
    max_funding_time_ms: int | None
    source_url: str
    downloaded_at_utc: str


class BacktestJobRequest(BaseModel):
    symbol: str = "BTCUSDT"
    cnn_gru_artifact_id: str
    variant: str
    seed: int
    config_revision_id: str | None = None


class BacktestReportOut(BaseModel):
    symbol: str
    artifact_id: str
    cnn_gru_artifact_id: str
    variant: str
    seed: int
    fold_artifact_id: str
    feature_artifact_id: str
    label_artifact_id: str
    code_version: str
    latency_scenarios_ms: list[int]
    temperature: float
    funding_data_available: bool
    scenarios: dict


# ----------------------------- Milestone 8: Frozen Final Test --------------------------------

class FinalFoldJobRequest(BaseModel):
    symbol: str = "BTCUSDT"
    reference_fold_artifact_id: str
    label_artifact_id: str
    config_revision_id: str | None = None


class FinalFoldReportOut(BaseModel):
    symbol: str
    artifact_id: str
    label_artifact_id: str
    fold_window: dict
    holdout_start_ms: int
    holdout_end_ms: int
    holdout: dict
    holdout_governance: str
    embargo_candles: int
    minimum_warmup_candles: int
    code_version: str
    segment_counts: dict
    purged_counts: dict


class FinalFoldFeaturesJobRequest(BaseModel):
    symbol: str = "BTCUSDT"
    reference_fold_artifact_id: str
    config_revision_id: str | None = None


class FreezeRequest(BaseModel):
    symbol: str = "BTCUSDT"
    final_fold_artifact_id: str
    feature_artifact_id: str
    cnn_gru_artifact_id: str
    variant: str
    seed: int
    cost_scenario: str
    latency_scenario_ms: int
    config_revision_id: str | None = None


class StudyGenerationOut(BaseModel):
    study_generation_id: str
    symbol: str
    status: str  # display-only label derived from `rerun_eligible` - never authoritative
    frozen_at_utc: str
    git_commit: str | None
    config_revision_id: str | None
    frozen_decisions: dict
    # Full, append-only attempt history - each entry {attempt, job_id, outcome, usable_result,
    # failure_reason, report_path, recorded_at}. The single source of truth for governance
    # (external review fix): a rerun is eligible only when `rerun_eligible` is true, which is
    # ALWAYS recomputed from this list server-side, never accepted from the client.
    attempts: list[dict]
    rerun_eligible: bool
    final_test_report_path: str | None


class FinalTestJobRequest(BaseModel):
    """Deliberately carries ONLY study_generation_id - no cost/latency/threshold override, and
    (per the external review's governance fix) no reopen-justification field either: whether a
    new attempt is allowed is decided entirely server-side from the study generation's recorded
    attempt history, never by anything the caller asserts."""
    symbol: str = "BTCUSDT"
    study_generation_id: str


class FinalTestReportOut(BaseModel):
    symbol: str
    study_generation_id: str
    attempt: int
    code_version: str
    execution_timestamp_utc: str
    request_hash: str
    prediction_file_hash: str
    trade_ledger_hash: str
    report_hash: str
    frozen_decisions: dict
    n_holdout_sequences: int
    n_trades: int
    economic_metrics: dict
    equity_curve: list[float]
    drawdown_curve_bps: list[float]
    stability_breakdowns: dict
    bootstrap_cis: dict
    cost_provenance: dict
    funding_provenance_by_trade_counts: dict
    trade_ledger: list[dict]


class AcceptanceChecklistItemOut(BaseModel):
    criterion: str
    description: str
    status: str
    detail: str


class PaperTradingJobRequest(BaseModel):
    """Milestone 9's ONLY official paper-trading entry point: a frozen study_generation_id -
    checkpoint, temperature, EV policy, cost/latency assumptions, feature/label versions, and
    sequence length are all loaded verbatim from it. There is deliberately no field here for
    picking a checkpoint/config directly - that would let paper trading silently evaluate a
    configuration other than the one Milestone 8 actually froze, defeating the point of this
    milestone's acceptance gate."""
    symbol: str = "BTCUSDT"
    study_generation_id: str


class PaperTradingStateOut(BaseModel):
    job_id: str
    symbol: str
    study_generation_id: str
    job_state: str
    last_processed_agg_trade_id: int
    next_expected_candle_start_ms: int
    open_position: dict | None
    recent_trades: list[dict]
    drift_snapshot: dict
    last_decision: dict | None
    updated_at: dt.datetime


class ReconciliationReportOut(BaseModel):
    date: str
    range_start_ms: int
    range_end_ms: int
    economic_metrics: dict
    entry_slippage_bps_mean: float | None
    exit_slippage_bps_mean: float | None
    funding_cost_bps_mean: float | None
    funding_observed_fraction: float | None
    n_trades: int


class InterpretabilityJobRequest(BaseModel):
    """Ablation importance + partial dependence against an already-trained CNN-GRU checkpoint's
    real outer-evaluation segment - inference only, never refits/retrains anything."""
    symbol: str = "BTCUSDT"
    fold_artifact_id: str
    feature_artifact_id: str
    cnn_gru_artifact_id: str
    variant: str
    seed: int
    sequence_length: int
    config_revision_id: str | None = None


class InterpretabilityReportOut(BaseModel):
    symbol: str
    artifact_id: str
    fold_artifact_id: str
    feature_artifact_id: str
    cnn_gru_artifact_id: str
    variant: str
    seed: int
    sequence_length: int
    class_order: list[str]
    n_outer_samples: int
    temperature: float
    scalar_feature_ablation: dict[str, float]
    timestep_ablation: list[float]
    partial_dependence: dict[str, dict]
