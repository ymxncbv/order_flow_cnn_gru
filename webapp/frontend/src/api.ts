export interface JobOut {
  id: string
  job_type: string
  resource_class: string
  state: string
  idempotency_key: string
  output_version: string | null
  current_stage: string | null
  progress_current: number
  progress_total: number
  error_message: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  heartbeat_at: string | null
}

export interface LogLine {
  ts: string
  level: string
  message: string
  [key: string]: unknown
}

export interface ConfigRevisionOut {
  id: string
  name: string
  revision: number
  status: string
  content_hash: string
  created_at: string
  committed_at: string | null
}

export interface TierUsageOut {
  tier: string
  bytes_used: number
  permanent: boolean
}

export interface StorageReportOut {
  tiers: TierUsageOut[]
  free_bytes: number
  total_bytes: number
  used_bytes: number
  safety_reserve_bytes: number
}

export interface ManifestOut {
  source_url: string
  filename: string
  symbol: string
  market: string
  data_type: string
  year: number
  month: number
  download_time_utc: string
  file_size_bytes: number
  expected_sha256: string
  actual_sha256: string
  checksum_valid: boolean
  parser_version: string
  data_version: string
  parse_status: string
  validation_status: string
  source_data_row_count: number
  bronze_row_count: number
  exact_duplicate_count: number
  conflicting_duplicate_count: number
  bronze_artifact_sha256: string
  bronze_schema_hash: string
  source_row_order_preserved: boolean
  source_checksum_text: string
  minimum_timestamp_ms: number
  maximum_timestamp_ms: number
  minimum_agg_trade_id: number
  maximum_agg_trade_id: number
  header_was_present: boolean
  bronze_partition_path: string
  expected_min_timestamp_check: string | null
  error_message: string | null
}

export interface CandleReportOut {
  symbol: string
  year: number
  month: number
  coverage_start_ms: number
  candle_table_path: string
  input_row_count: number
  canonical_row_count: number
  exact_duplicates_collapsed: number
  conflicting_duplicate_count: number
  total_candle_slots: number
  valid_candle_count: number
  invalid_candle_count: number
  invalid_reason_counts: Record<string, number>
  invariant_violations: string[]
}

export interface FoldWindowOut {
  fold_id: number
  fit_start_ms: number
  fit_end_ms: number
  inner_calibration_start_ms: number
  inner_calibration_end_ms: number
  outer_evaluation_start_ms: number
  outer_evaluation_end_ms: number
}

export interface WindowPlanOut {
  symbol: string
  earliest_available_ms: number
  latest_available_ms: number
  holdout_start_ms: number
  holdout_end_ms: number
  folds: FoldWindowOut[]
  insufficient_data_reason: string | null
}

export interface FeatureReportOut {
  symbol: string
  fold_id: number
  artifact_id: string
  feature_version: string
  code_version: string
  candle_count: number
  fold_window: FoldWindowOut
  input_hashes: Record<string, { candles_sha256: string; bronze_sha256: string | null }>
  grid_calibration: {
    range_bps: number
    number_of_bins: number
    range_quantile: number
    candle_count_used: number
  }
  scaler: {
    center: Record<string, number>
    scale: Record<string, number>
    iqr: Record<string, number>
    clip_min: number
    clip_max: number
  }
}

export interface PrefixInvarianceReportOut {
  cutoff_indices: number[]
  passed: boolean
  max_abs_diff_by_feature: Record<string, number>
  failing_features: string[]
  error: string | null
}

export interface FootprintHeatmapOut {
  candle_start_ms: number[]
  volume_shape: number[][]
  delta_shape: number[][]
  number_of_bins: number
  sampled_candles: number
  total_candles: number
}

export interface LabelReportOut {
  symbol: string
  artifact_id: string
  code_version: string
  range_start_ms: number
  range_end_ms: number
  label_config: Record<string, number>
  label_config_hash: string
  decision_candle_count: number
  valid_label_count: number
  same_ms_opposite_barrier_count: number
}

export interface FoldReportOut {
  symbol: string
  artifact_id: string
  fold_id: number
  label_artifact_id: string
  fold_window: FoldWindowOut
  holdout_start_ms: number
  holdout_end_ms: number
  holdout: { total_rows: number; sealed: boolean }
  holdout_governance: string
  embargo_candles: number
  segment_counts: Record<string, number>
  purged_counts: Record<string, number>
}

export interface SegmentDistribution {
  count: number
  p_down?: number
  p_neutral?: number
  p_up?: number
  sealed?: boolean
}

export interface LabelDistributionOut {
  segments: Record<string, SegmentDistribution>
  warnings: string[]
}

export interface BaselineReportOut {
  name: string
  kind: string
  seed: number | null
  outer_evaluation_metrics: {
    n: number
    multiclass_log_loss: number
    accuracy: number
    balanced_accuracy: number
    macro_f1: number
    per_class_precision: Record<string, number>
    per_class_recall: Record<string, number>
    per_class_f1: Record<string, number>
    confusion_matrix: number[][]
    per_class_roc_auc_ovr: Record<string, number>
    macro_roc_auc_ovr: number
    brier_score: number
    expected_calibration_error: number
    class_support: Record<string, number>
  }
  training_history: Record<string, number>[] | null
  fit_row_count: number
  inner_row_count: number
  outer_row_count: number
}

export interface ExperimentReportOut {
  symbol: string
  fold_id: number
  artifact_id: string
  fold_artifact_id: string
  feature_artifact_id: string
  class_order: string[]
  model_config: Record<string, unknown>
  training_config: Record<string, unknown>
  seed: number
  code_version: string
  segment_row_counts: Record<string, number>
  baselines: BaselineReportOut[]
}

export interface CNNGRUEstimateOut {
  stage: string
  seed_count: number
  variant_count: number
  total_training_runs: number
  max_epochs: number
  sequence_length: number
  estimated_checkpoint_bytes_per_run: number
  estimated_total_checkpoint_bytes: number
  gpu_available: boolean
}

export interface SeedRunReportOut {
  seed: number
  derived_seed: number
  loss_variant: string
  best_epoch: number
  training_history: { epoch: number; training_loss: number; inner_calibration_loss: number; learning_rate: number }[]
  temperature: number
  inner_calibration_metrics_raw: BaselineReportOut['outer_evaluation_metrics']
  inner_calibration_metrics_calibrated: BaselineReportOut['outer_evaluation_metrics']
  outer_evaluation_metrics_raw: BaselineReportOut['outer_evaluation_metrics']
  outer_evaluation_metrics_calibrated: BaselineReportOut['outer_evaluation_metrics']
  reproducibility_record: Record<string, unknown>
  model_checksum: string
  checkpoint_filename: string
}

export interface MetricAggregate {
  median: number
  best: number
  worst: number
  std: number
  n_seeds: number
}

export interface CNNGRUReportOut {
  symbol: string
  fold_id: number
  artifact_id: string
  fold_artifact_id: string
  feature_artifact_id: string
  class_order: string[]
  sequence_length: number
  reject_sequences_with_invalid_candles: boolean
  stage: string
  model_config: Record<string, unknown>
  training_config: Record<string, unknown>
  code_version: string
  segment_row_counts: Record<string, number>
  seed_runs: Record<string, SeedRunReportOut[]>
  aggregates: Record<string, Record<string, MetricAggregate>>
}

export interface FundingManifestOut {
  symbol: string
  artifact_id: string
  code_version: string
  range_start_ms: number
  range_end_ms: number
  row_count: number
  min_funding_time_ms: number | null
  max_funding_time_ms: number | null
  source_url: string
  downloaded_at_utc: string
}

export interface EconomicMetricsOut {
  n_trades: number
  total_net_return_bps: number
  annualized_return_pct: number | null
  max_drawdown_bps: number
  return_over_max_drawdown: number | null
  sharpe_ratio: number | null
  sortino_ratio: number | null
  profit_factor: number | null
  average_net_bps_per_trade: number
  median_net_bps_per_trade: number
  win_rate: number
  long_trade_count: number
  short_trade_count: number
  turnover_per_day: number
  market_exposure: number
  average_holding_time_ms: number
  maximum_holding_time_ms: number
  consecutive_wins: number
  consecutive_losses: number
  worst_trade_bps: number
  best_trade_bps: number
}

export interface BootstrapCIOut {
  point_estimate: number | null
  ci_low: number | null
  ci_high: number | null
  n_resamples: number
  block_length: number
}

export interface TradeLedgerRow {
  decision_time_ms: number
  direction: string
  entry_time_ms: number
  exit_time_ms: number
  net_bps: number
  holding_time_ms: number
  funding_provenance: string
}

export interface LatencyScenarioReport {
  n_trades: number
  economic_metrics: EconomicMetricsOut
  equity_curve: number[]
  drawdown_curve_bps: number[]
  stability_breakdowns: Record<string, Record<string, EconomicMetricsOut>>
  bootstrap_cis: Record<string, BootstrapCIOut>
  cost_provenance: { fees: string; spread: string; market_impact: string; latency: string; funding: string }
  funding_provenance_by_trade_counts: Record<string, number>
  trade_ledger: TradeLedgerRow[]
}

export interface CostScenarioReport {
  cost_values: Record<string, number>
  cost_provenance: string
  policy: Record<string, unknown>
  latency_scenarios: Record<string, LatencyScenarioReport>
}

export interface BacktestReportOut {
  symbol: string
  artifact_id: string
  cnn_gru_artifact_id: string
  variant: string
  seed: number
  fold_artifact_id: string
  feature_artifact_id: string
  label_artifact_id: string
  code_version: string
  latency_scenarios_ms: number[]
  temperature: number
  funding_data_available: boolean
  scenarios: Record<string, CostScenarioReport>
}

export interface FinalFoldReportOut {
  symbol: string
  artifact_id: string
  label_artifact_id: string
  fold_window: Record<string, number>
  holdout_start_ms: number
  holdout_end_ms: number
  holdout: { total_rows: number; sealed: boolean }
  holdout_governance: string
  embargo_candles: number
  minimum_warmup_candles: number
  code_version: string
  segment_counts: Record<string, number>
  purged_counts: Record<string, number>
}

export interface FinalTestAttemptOut {
  attempt: number
  job_id: string
  outcome: 'SUCCESS' | 'OPERATIONAL_FAILURE' | 'FAILURE_WITH_USABLE_RESULT'
  usable_result: boolean
  failure_reason: string | null
  report_path: string | null
  recorded_at: string
}

export interface StudyGenerationOut {
  study_generation_id: string
  symbol: string
  status: 'OPEN' | 'CLOSED'
  frozen_at_utc: string
  git_commit: string | null
  config_revision_id: string | null
  frozen_decisions: Record<string, unknown>
  // Full, system-recorded attempt history - the only source of truth for whether another
  // attempt may ever be submitted (rerun_eligible is always recomputed server-side from this).
  attempts: FinalTestAttemptOut[]
  rerun_eligible: boolean
  final_test_report_path: string | null
}

export interface AcceptanceChecklistItemOut {
  criterion: string
  description: string
  status: 'pass' | 'fail' | 'warn' | 'not_yet_applicable'
  detail: string
}

export interface StudyGenerationDetailOut extends StudyGenerationOut {
  acceptance_checklist: AcceptanceChecklistItemOut[]
}

export interface FinalTestReportOut {
  symbol: string
  study_generation_id: string
  attempt: number
  code_version: string
  execution_timestamp_utc: string
  request_hash: string
  prediction_file_hash: string
  trade_ledger_hash: string
  report_hash: string
  frozen_decisions: Record<string, unknown>
  n_holdout_sequences: number
  n_trades: number
  economic_metrics: EconomicMetricsOut
  equity_curve: number[]
  drawdown_curve_bps: number[]
  stability_breakdowns: Record<string, Record<string, EconomicMetricsOut>>
  bootstrap_cis: Record<string, BootstrapCIOut>
  cost_provenance: Record<string, string>
  funding_provenance_by_trade_counts: Record<string, number>
  trade_ledger: TradeLedgerRow[]
}

export interface PaperTradingStateOut {
  job_id: string
  symbol: string
  study_generation_id: string
  job_state: string
  last_processed_agg_trade_id: number
  next_expected_candle_start_ms: number
  open_position: {
    decision_candle_start_ms: number
    decision_time_ms: number
    direction: string
    sigma_label: number
  } | null
  recent_trades: TradeLedgerRow[]
  drift_snapshot: {
    data: Record<string, number>
    features: Record<string, { live_mean: number; training_center: number; training_scale: number; clip_hit_rate: number }>
    grid_drift: Record<string, number>
    predictions: Record<string, number>
  }
  last_decision: {
    direction: string
    ev_long_bps: number
    ev_short_bps: number
    p_up: number
    p_down: number
    p_neutral: number
    barrier_bps: number
  } | null
  updated_at: string
}

export interface ReconciliationReportOut {
  date: string
  range_start_ms: number
  range_end_ms: number
  economic_metrics: EconomicMetricsOut
  entry_slippage_bps_mean: number | null
  exit_slippage_bps_mean: number | null
  funding_cost_bps_mean: number | null
  funding_observed_fraction: number | null
  n_trades: number
}

export interface PartialDependenceOut {
  feature_name: string
  grid_values: number[]
  mean_proba: Record<string, number[]>
}

export interface InterpretabilityReportOut {
  symbol: string
  artifact_id: string
  fold_artifact_id: string
  feature_artifact_id: string
  cnn_gru_artifact_id: string
  variant: string
  seed: number
  sequence_length: number
  class_order: string[]
  n_outer_samples: number
  temperature: number
  scalar_feature_ablation: Record<string, number>
  timestep_ablation: number[]
  partial_dependence: Record<string, PartialDependenceOut>
}

const API_BASE = '/api'

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(API_BASE + path, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
  if (!res.ok) {
    const body = await res.text()
    throw new Error(`${res.status} ${res.statusText}: ${body}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => request<{ status: string }>('/health'),

  listJobs: (state?: string) =>
    request<JobOut[]>(`/jobs${state ? `?state=${state}` : ''}`),
  getJob: (id: string) => request<JobOut>(`/jobs/${id}`),
  getJobLog: (id: string, tail = 200) =>
    request<LogLine[]>(`/jobs/${id}/log?tail=${tail}`),
  submitJob: (jobType: string, params: Record<string, unknown>) =>
    request<JobOut>('/jobs', {
      method: 'POST',
      body: JSON.stringify({ job_type: jobType, params }),
    }),
  cancelJob: (id: string) =>
    request<JobOut>(`/jobs/${id}/cancel`, { method: 'POST' }),

  listConfigs: (name?: string) =>
    request<ConfigRevisionOut[]>(`/configs${name ? `?name=${name}` : ''}`),
  createDraft: (name: string, contentYaml: string) =>
    request<ConfigRevisionOut>('/configs', {
      method: 'POST',
      body: JSON.stringify({ name, content_yaml: contentYaml }),
    }),
  commitConfig: (id: string) =>
    request<ConfigRevisionOut>(`/configs/${id}/commit`, { method: 'POST' }),

  storageUsage: () => request<StorageReportOut>('/storage/usage'),
  storageCleanup: (dryRun: boolean) =>
    request<{ dry_run: boolean; removed: string[] }>(
      `/storage/cleanup?dry_run=${dryRun}`,
      { method: 'POST' },
    ),

  submitIngestionRange: (
    symbol: string,
    startYear: number,
    startMonth: number,
    endYear: number,
    endMonth: number,
  ) =>
    request<JobOut[]>('/ingestion/jobs', {
      method: 'POST',
      body: JSON.stringify({
        symbol,
        start_year: startYear,
        start_month: startMonth,
        end_year: endYear,
        end_month: endMonth,
      }),
    }),
  listManifests: (symbol?: string) =>
    request<ManifestOut[]>(`/ingestion/manifests${symbol ? `?symbol=${symbol}` : ''}`),

  submitCandleBuildRange: (
    symbol: string,
    startYear: number,
    startMonth: number,
    endYear: number,
    endMonth: number,
  ) =>
    request<JobOut[]>('/candles/jobs', {
      method: 'POST',
      body: JSON.stringify({
        symbol,
        start_year: startYear,
        start_month: startMonth,
        end_year: endYear,
        end_month: endMonth,
      }),
    }),
  submitEnrichmentCacheRebuild: (
    symbol: string,
    startYear: number,
    startMonth: number,
    endYear: number,
    endMonth: number,
  ) =>
    request<JobOut[]>('/candles/enrichment-cache/jobs', {
      method: 'POST',
      body: JSON.stringify({
        symbol,
        start_year: startYear,
        start_month: startMonth,
        end_year: endYear,
        end_month: endMonth,
      }),
    }),
  listCandleReports: (symbol?: string) =>
    request<CandleReportOut[]>(`/candles/reports${symbol ? `?symbol=${symbol}` : ''}`),

  getWindowPlan: (symbol: string, configRevisionId?: string) =>
    request<WindowPlanOut>(
      `/features/window-plan?symbol=${symbol}${configRevisionId ? `&config_revision_id=${configRevisionId}` : ''}`,
    ),
  submitFeatureBuild: (symbol: string, foldId: number, configRevisionId?: string) =>
    request<JobOut>('/features/jobs', {
      method: 'POST',
      body: JSON.stringify({ symbol, fold_id: foldId, config_revision_id: configRevisionId ?? null }),
    }),
  listFeatureReports: (symbol?: string) =>
    request<FeatureReportOut[]>(`/features/reports${symbol ? `?symbol=${symbol}` : ''}`),
  submitPrefixInvarianceCheck: (symbol: string, artifactId: string) =>
    request<JobOut>('/features/prefix-invariance/jobs', {
      method: 'POST',
      body: JSON.stringify({ symbol, artifact_id: artifactId }),
    }),
  getPrefixInvarianceReport: (symbol: string, artifactId: string) =>
    request<PrefixInvarianceReportOut | null>(
      `/features/prefix-invariance/reports/${symbol}/${artifactId}`,
    ),
  getFootprintHeatmap: (symbol: string, artifactId: string, maxCandles = 300) =>
    request<FootprintHeatmapOut>(
      `/features/footprint-heatmap/${symbol}/${artifactId}?max_candles=${maxCandles}`,
    ),

  submitLabelBuild: (symbol: string, configRevisionId?: string) =>
    request<JobOut>('/labels/jobs', {
      method: 'POST',
      body: JSON.stringify({ symbol, config_revision_id: configRevisionId ?? null }),
    }),
  listLabelReports: (symbol?: string) =>
    request<LabelReportOut[]>(`/labels/reports${symbol ? `?symbol=${symbol}` : ''}`),
  submitPurgedFoldBuild: (symbol: string, foldId: number, labelArtifactId: string,
                           configRevisionId?: string) =>
    request<JobOut>('/folds/jobs', {
      method: 'POST',
      body: JSON.stringify({ symbol, fold_id: foldId, label_artifact_id: labelArtifactId,
                              config_revision_id: configRevisionId ?? null }),
    }),
  listFoldReports: (symbol?: string) =>
    request<FoldReportOut[]>(`/folds/reports${symbol ? `?symbol=${symbol}` : ''}`),
  getLabelDistribution: (symbol: string, artifactId: string) =>
    request<LabelDistributionOut>(`/folds/label-distribution/${symbol}/${artifactId}`),

  submitBaselineRun: (symbol: string, foldArtifactId: string, featureArtifactId: string,
                        configRevisionId?: string) =>
    request<JobOut>('/experiments/jobs', {
      method: 'POST',
      body: JSON.stringify({ symbol, fold_artifact_id: foldArtifactId,
                              feature_artifact_id: featureArtifactId,
                              config_revision_id: configRevisionId ?? null }),
    }),
  listExperimentReports: (symbol?: string) =>
    request<ExperimentReportOut[]>(`/experiments/reports${symbol ? `?symbol=${symbol}` : ''}`),

  estimateCnnGru: (stage: string, sequenceLength?: number, configRevisionId?: string) =>
    request<CNNGRUEstimateOut>('/training/cnn-gru/estimate', {
      method: 'POST',
      body: JSON.stringify({ stage, sequence_length: sequenceLength ?? null,
                              config_revision_id: configRevisionId ?? null }),
    }),
  submitCnnGruRun: (symbol: string, foldArtifactId: string, featureArtifactId: string,
                     stage: string, sequenceLength?: number, configRevisionId?: string) =>
    request<JobOut>('/training/cnn-gru/jobs', {
      method: 'POST',
      body: JSON.stringify({ symbol, fold_artifact_id: foldArtifactId,
                              feature_artifact_id: featureArtifactId, stage,
                              sequence_length: sequenceLength ?? null,
                              config_revision_id: configRevisionId ?? null }),
    }),
  listCnnGruReports: (symbol?: string) =>
    request<CNNGRUReportOut[]>(`/training/cnn-gru/reports${symbol ? `?symbol=${symbol}` : ''}`),

  submitFundingIngest: (symbol: string, startMs: number, endMs: number) =>
    request<JobOut>('/funding/jobs', {
      method: 'POST',
      body: JSON.stringify({ symbol, start_ms: startMs, end_ms: endMs }),
    }),
  listFundingManifests: (symbol?: string) =>
    request<FundingManifestOut[]>(`/funding/manifests${symbol ? `?symbol=${symbol}` : ''}`),

  submitBacktestRun: (symbol: string, cnnGruArtifactId: string, variant: string, seed: number,
                       configRevisionId?: string) =>
    request<JobOut>('/backtest/jobs', {
      method: 'POST',
      body: JSON.stringify({ symbol, cnn_gru_artifact_id: cnnGruArtifactId, variant, seed,
                              config_revision_id: configRevisionId ?? null }),
    }),
  listBacktestReports: (symbol?: string) =>
    request<BacktestReportOut[]>(`/backtest/reports${symbol ? `?symbol=${symbol}` : ''}`),

  submitFinalFoldBuild: (symbol: string, referenceFoldArtifactId: string, labelArtifactId: string,
                          configRevisionId?: string) =>
    request<JobOut>('/final_test/final_fold/jobs', {
      method: 'POST',
      body: JSON.stringify({ symbol, reference_fold_artifact_id: referenceFoldArtifactId,
                              label_artifact_id: labelArtifactId,
                              config_revision_id: configRevisionId ?? null }),
    }),
  listFinalFoldReports: (symbol?: string) =>
    request<FinalFoldReportOut[]>(`/final_test/final_fold/reports${symbol ? `?symbol=${symbol}` : ''}`),
  submitFinalFoldFeaturesBuild: (symbol: string, referenceFoldArtifactId: string,
                                  configRevisionId?: string) =>
    request<JobOut>('/final_test/final_fold_features/jobs', {
      method: 'POST',
      body: JSON.stringify({ symbol, reference_fold_artifact_id: referenceFoldArtifactId,
                              config_revision_id: configRevisionId ?? null }),
    }),

  freezeStudyGeneration: (req: {
    symbol: string, final_fold_artifact_id: string, feature_artifact_id: string,
    cnn_gru_artifact_id: string, variant: string, seed: number, cost_scenario: string,
    latency_scenario_ms: number, config_revision_id?: string,
  }) =>
    request<StudyGenerationOut>('/final_test/freeze', {
      method: 'POST',
      body: JSON.stringify({ ...req, config_revision_id: req.config_revision_id ?? null }),
    }),
  listStudyGenerations: (symbol?: string) =>
    request<StudyGenerationOut[]>(`/final_test/study_generations${symbol ? `?symbol=${symbol}` : ''}`),
  getStudyGenerationDetail: (studyGenerationId: string) =>
    request<StudyGenerationDetailOut>(`/final_test/study_generations/${studyGenerationId}`),
  // No reopen-justification field: eligibility is decided entirely server-side from the study
  // generation's recorded attempt history (external review's governance fix).
  submitFinalTestRun: (symbol: string, studyGenerationId: string) =>
    request<JobOut>('/final_test/jobs', {
      method: 'POST',
      body: JSON.stringify({ symbol, study_generation_id: studyGenerationId }),
    }),
  listFinalTestReports: (symbol?: string) =>
    request<FinalTestReportOut[]>(`/final_test/reports${symbol ? `?symbol=${symbol}` : ''}`),

  // Milestone 9: the only field is study_generation_id - no direct-checkpoint override exists,
  // so paper trading can never accidentally evaluate a configuration other than the one
  // Milestone 8 froze.
  submitPaperTradingRun: (symbol: string, studyGenerationId: string) =>
    request<JobOut>('/paper_trading/jobs', {
      method: 'POST',
      body: JSON.stringify({ symbol, study_generation_id: studyGenerationId }),
    }),
  getPaperTradingState: (jobId: string) =>
    request<PaperTradingStateOut>(`/paper_trading/state/${jobId}`),
  getPaperTradingReconciliation: (jobId: string, date: string) =>
    request<ReconciliationReportOut>(`/paper_trading/reconciliation/${date}?job_id=${jobId}`),

  // Post-Milestone-9: model interpretability (ablation + partial dependence) against an
  // already-trained CNN-GRU checkpoint - inference only, never refits anything.
  submitInterpretabilityRun: (req: {
    symbol: string, fold_artifact_id: string, feature_artifact_id: string,
    cnn_gru_artifact_id: string, variant: string, seed: number, sequence_length: number,
    config_revision_id?: string,
  }) =>
    request<JobOut>('/interpretability/jobs', {
      method: 'POST',
      body: JSON.stringify({ ...req, config_revision_id: req.config_revision_id ?? null }),
    }),
  listInterpretabilityReports: (symbol?: string) =>
    request<InterpretabilityReportOut[]>(`/interpretability/reports${symbol ? `?symbol=${symbol}` : ''}`),
}
