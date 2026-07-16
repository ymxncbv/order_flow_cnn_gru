"""Pydantic schema for config/base.yaml (systemplan.txt section 31), extended with the
storage/funding/splits fields required by the engineering-review amendments (FR-B, FR-D, FR-F).

This is the schema used for both draft validation and committed-revision validation in the
orchestration web app (see webapp/backend/app/models.py ConfigRevision).
"""
from __future__ import annotations

from typing import Any, List, Union

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectConfig(StrictModel):
    name: str
    version: int


class SourceConfig(StrictModel):
    venue: str
    market: str
    symbol: str
    data_type: str
    archive_prefix: str
    expected_min_timestamp_utc: str
    verify_checksums: bool
    preserve_raw_archives: bool
    detect_archive_replacements: bool


class StorageConfig(StrictModel):
    scratch_dir: str
    storage_budget_gb: float
    safety_reserve_gb: float
    permanent_tiers: List[str]
    ephemeral_tiers: List[str]


class TimeConfig(StrictModel):
    timezone: str
    candle_interval_ms: int
    candle_close_grace_ms: int
    maximum_entry_delay_ms: int


class IngestionConfig(StrictModel):
    chunk_rows: int
    sort_keys: List[str]
    exact_duplicate_policy: str
    conflicting_duplicate_policy: str
    missing_candle_policy: str
    incomplete_first_candle_policy: str
    incomplete_last_candle_policy: str


class FootprintConfig(StrictModel):
    anchor: str
    coordinate: str
    number_of_bins: int
    range_quantile: float
    range_rounding_bps: float
    channels: List[str]
    clip_overflow_to_edge_buckets: bool
    store_overflow_fractions: bool
    epsilon: float


class RollingConfig(StrictModel):
    minimum_warmup_candles: int
    volume_half_life: int
    record_count_half_life: int
    volatility_short_half_life: int
    volatility_long_half_life: int
    sigma_floor: float


class ScalarsConfig(StrictModel):
    features: List[str]
    robust_scaling: bool
    clip_min: float
    clip_max: float


class LabelsConfig(StrictModel):
    type: str
    class_order: List[str]
    horizon_candles: int
    barrier_multiplier: float
    edge_buffer_bps: float
    entry_latency_ms: int
    use_trade_path: bool
    tie_breaker: List[str]


class FundingConfig(StrictModel):
    historical_ingestion_enabled: bool
    conservative_allowance_bps: float


class CostsConfig(StrictModel):
    fee_entry_bps: Union[float, str]
    fee_exit_bps: Union[float, str]
    half_spread_entry_bps: Union[float, str]
    half_spread_exit_bps: Union[float, str]
    market_impact_entry_bps: Union[float, str]
    market_impact_exit_bps: Union[float, str]
    funding_allowance_bps: Union[float, str]


class DatasetConfig(StrictModel):
    primary_sequence_length: int
    sequence_length_experiments: List[int]
    training_stride: int
    reject_sequences_with_invalid_candles: bool


class SplitsConfig(StrictModel):
    strategy: str
    minimum_training_months: int
    inner_calibration_months: int
    validation_months: int
    step_months: int
    final_test_months: int
    purge_by_actual_label_end_time: bool
    strict_feature_embargo_candles: int
    strict_stress_test_embargo_candles: int


class CNNConfig(StrictModel):
    conv1_out: int
    conv1_kernel: int
    conv1_stride: int
    conv2_out: int
    conv2_kernel: int
    conv2_stride: int
    conv3_out: int
    conv3_kernel: int
    conv3_stride: int
    adaptive_pool_width: int
    embedding_size: int
    activation: str
    normalization: str


class ScalarEncoderConfig(StrictModel):
    output_size: int


class GRUConfig(StrictModel):
    hidden_size: int
    layers: int
    bidirectional: bool


class HeadConfig(StrictModel):
    hidden_size: int
    dropout: float
    output_classes: int


class ModelConfig(StrictModel):
    profile_channels: int
    price_bins: int
    cnn: CNNConfig
    scalar_encoder: ScalarEncoderConfig
    gru: GRUConfig
    latest_token_skip_connection: bool
    head: HeadConfig


class TrainingConfig(StrictModel):
    optimizer: str
    learning_rate: float
    weight_decay: float
    effective_batch_size: int
    maximum_epochs: int
    early_stopping_metric: str
    early_stopping_patience: int
    lr_reduce_factor: float
    lr_reduce_patience: int
    gradient_clip_norm: float
    seeds: List[int]
    mixed_precision: bool
    stage: str
    # systemplan.txt 20.4: "use these weights only if class imbalance is materially affecting
    # minority-class learning" - Milestone 6's CNNGRUTrainer always ALSO runs the unweighted
    # ablation regardless of this flag ("always report an unweighted-loss experiment").
    # Defaulted (not required) so config revisions committed before Milestone 6 - immutable
    # once committed - still parse under the current schema instead of becoming unloadable.
    use_class_weights: bool = True


class CalibrationConfig(StrictModel):
    method: str
    fit_on: str


class PolicyConfig(StrictModel):
    type: str
    maximum_open_positions: int
    allow_pyramiding: bool
    allow_reversal_while_open: bool
    minimum_ev_bps: Union[float, str]


class CostScenarioValues(StrictModel):
    fee_entry_bps: float
    fee_exit_bps: float
    half_spread_entry_bps: float
    half_spread_exit_bps: float
    market_impact_entry_bps: float
    market_impact_exit_bps: float
    funding_allowance_bps: float


class BacktestConfig(StrictModel):
    position_sizing: str
    include_fees: bool
    include_spread: bool
    include_market_impact: bool
    include_latency: bool
    include_funding: bool
    cost_scenarios: List[str]
    # Milestone 7 (24.7): real per-scenario cost values. Defaulted to {} (not required) so
    # config revisions committed before Milestone 7 - immutable once committed - still parse;
    # when empty, the backtest runner derives low/base/stress by scaling the single `costs:`
    # section (0.5x / 1x / 2x), tagged in reports as "auto-derived", never as "measured".
    cost_scenario_values: dict[str, CostScenarioValues] = {}
    # 17.2: the four initial research latency scenarios (ms). Not a statement about actual
    # production latency.
    latency_scenarios_ms: List[int] = [100, 250, 500, 1000]


class MonitoringConfig(StrictModel):
    track_overflow_rate: bool
    track_feature_drift: bool
    track_probability_drift: bool
    track_calibration: bool
    track_execution_slippage: bool


class RootConfig(StrictModel):
    project: ProjectConfig
    source: SourceConfig
    storage: StorageConfig
    time: TimeConfig
    ingestion: IngestionConfig
    footprint: FootprintConfig
    rolling: RollingConfig
    scalars: ScalarsConfig
    labels: LabelsConfig
    funding: FundingConfig
    costs: CostsConfig
    dataset: DatasetConfig
    splits: SplitsConfig
    model: ModelConfig
    training: TrainingConfig
    calibration: CalibrationConfig
    policy: PolicyConfig
    backtest: BacktestConfig
    monitoring: MonitoringConfig


def parse_config(raw: dict[str, Any]) -> RootConfig:
    return RootConfig.model_validate(raw)
