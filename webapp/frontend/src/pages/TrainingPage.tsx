import { Fragment, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type CNNGRUEstimateOut, type CNNGRUReportOut, type MetricAggregate } from '../api'
import { usePolling } from '../hooks/usePolling'
import TrainingCurveChart from '../components/TrainingCurveChart'

const STAGES = ['smoke', 'screening', 'confirmation'] as const

function fmt(x: number, digits = 3): string {
  return Number.isFinite(x) ? x.toFixed(digits) : 'n/a'
}

function AggregateTable({ aggregates }: { aggregates: Record<string, Record<string, MetricAggregate>> }) {
  const variants = Object.keys(aggregates)
  const metrics = ['balanced_accuracy', 'macro_f1', 'multiclass_log_loss', 'brier_score', 'expected_calibration_error']
  return (
    <table className="data-table">
      <thead>
        <tr>
          <th>Variant</th>
          <th>Metric</th>
          <th>Median</th>
          <th>Best</th>
          <th>Worst</th>
          <th>Std</th>
          <th>n seeds</th>
        </tr>
      </thead>
      <tbody>
        {variants.flatMap((variant) =>
          metrics
            .filter((m) => aggregates[variant][m])
            .map((m) => {
              const agg = aggregates[variant][m]
              return (
                <tr key={`${variant}-${m}`}>
                  <td>{variant}</td>
                  <td>{m}</td>
                  <td>{fmt(agg.median)}</td>
                  <td>{fmt(agg.best)}</td>
                  <td>{fmt(agg.worst)}</td>
                  <td>{fmt(agg.std)}</td>
                  <td>{agg.n_seeds}</td>
                </tr>
              )
            }),
        )}
      </tbody>
    </table>
  )
}

function ReportCard({ report }: { report: CNNGRUReportOut }) {
  const [expandedSeed, setExpandedSeed] = useState<string | null>(null)
  return (
    <div className="card">
      <h3>
        Fold {report.fold_id} &mdash; CNN-GRU {report.artifact_id}{' '}
        <span className="badge" style={{ background: '#eda100', color: '#3a2900' }}>{report.stage}</span>
      </h3>
      <p style={{ fontSize: 13, opacity: 0.75 }}>
        fold_artifact={report.fold_artifact_id} &nbsp;|&nbsp; feature_artifact={report.feature_artifact_id}
        &nbsp;|&nbsp; sequence_length={report.sequence_length} &nbsp;|&nbsp; rows: fit={report.segment_row_counts.fit},
        inner={report.segment_row_counts.inner_calibration}, outer={report.segment_row_counts.outer_evaluation}
      </p>
      <p style={{ fontSize: 13, opacity: 0.75 }}>
        Outer-evaluation, calibrated (temperature scaling fit on inner_calibration only, per FR-D) &mdash;
        aggregated across seeds, never only the best seed (20.5):
      </p>
      <AggregateTable aggregates={report.aggregates} />

      {Object.entries(report.seed_runs).map(([variant, runs]) => (
        <div key={variant} style={{ marginTop: 12 }}>
          <h4 style={{ marginBottom: 4 }}>{variant} &mdash; per-seed detail</h4>
          <table className="data-table">
            <thead>
              <tr>
                <th>Seed</th><th>Best epoch</th><th>Temperature</th>
                <th>Outer bal. acc (raw)</th><th>Outer bal. acc (calibrated)</th>
                <th>Outer log loss (calibrated)</th><th></th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => {
                const key = `${variant}-${r.seed}`
                return (
                  <Fragment key={key}>
                    <tr>
                      <td>{r.seed}</td>
                      <td>{r.best_epoch}</td>
                      <td>{fmt(r.temperature)}</td>
                      <td>{fmt(r.outer_evaluation_metrics_raw.balanced_accuracy as number)}</td>
                      <td>{fmt(r.outer_evaluation_metrics_calibrated.balanced_accuracy as number)}</td>
                      <td>{fmt(r.outer_evaluation_metrics_calibrated.multiclass_log_loss as number)}</td>
                      <td>
                        <button onClick={() => setExpandedSeed(expandedSeed === key ? null : key)}>
                          {expandedSeed === key ? 'hide curve' : 'training curve'}
                        </button>
                      </td>
                    </tr>
                    {expandedSeed === key && (
                      <tr>
                        <td colSpan={7}>
                          <TrainingCurveChart history={r.training_history} />
                          <details style={{ marginTop: 8 }}>
                            <summary style={{ cursor: 'pointer', fontSize: 12 }}>reproducibility record</summary>
                            <pre style={{ fontSize: 11, overflowX: 'auto' }}>
                              {JSON.stringify(r.reproducibility_record, null, 2)}
                            </pre>
                          </details>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                )
              })}
            </tbody>
          </table>
        </div>
      ))}
    </div>
  )
}

export default function TrainingPage() {
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [foldArtifactId, setFoldArtifactId] = useState('')
  const [featureArtifactId, setFeatureArtifactId] = useState('')
  const [stage, setStage] = useState<(typeof STAGES)[number]>('smoke')
  const [sequenceLength, setSequenceLength] = useState('')
  const [configRevisionId, setConfigRevisionId] = useState('')
  const [estimate, setEstimate] = useState<CNNGRUEstimateOut | null>(null)
  const [reports, setReports] = useState<CNNGRUReportOut[]>([])
  const [submittedJobIds, setSubmittedJobIds] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)

  usePolling(() => {
    api.listCnnGruReports(symbol).then(setReports).catch((e) => setError(String(e)))
  }, 8000)

  async function onEstimate() {
    setError(null)
    try {
      const est = await api.estimateCnnGru(stage, sequenceLength ? Number(sequenceLength) : undefined,
                                            configRevisionId || undefined)
      setEstimate(est)
    } catch (e) {
      setError(String(e))
    }
  }

  async function onSubmit() {
    setError(null)
    try {
      const job = await api.submitCnnGruRun(symbol, foldArtifactId, featureArtifactId, stage,
                                             sequenceLength ? Number(sequenceLength) : undefined,
                                             configRevisionId || undefined)
      setSubmittedJobIds((prev) => [job.id, ...prev])
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div>
      <h2>Training (CNN-GRU)</h2>
      <p style={{ fontSize: 13, opacity: 0.7 }}>
        CNNGRUTrainer (systemplan.txt 19-21): staged promotion (smoke &rarr; screening &rarr;
        confirmation) - smoke/screening results are diagnostic only and must never be read as
        final evidence. Early stopping, LR scheduling, and temperature calibration are all fit
        strictly on inner_calibration (FR-D); outer-evaluation is scored once per trained
        model, after calibration. Every stage always includes the mandatory unweighted-loss
        ablation (20.4) alongside the class-weighted run.
      </p>

      <div className="card">
        <h3>Launch</h3>
        <div className="form-row">
          <label>symbol: <input value={symbol} onChange={(e) => setSymbol(e.target.value)} style={{ width: 100 }} /></label>
          <label>stage:{' '}
            <select value={stage} onChange={(e) => setStage(e.target.value as typeof stage)}>
              {STAGES.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          </label>
          <label>sequence_length: <input value={sequenceLength} onChange={(e) => setSequenceLength(e.target.value)}
            style={{ width: 80 }} placeholder="config default" /></label>
        </div>
        <div className="form-row">
          <label>fold_artifact_id: <input value={foldArtifactId}
            onChange={(e) => setFoldArtifactId(e.target.value)} style={{ width: 160 }} /></label>
          <label>feature_artifact_id: <input value={featureArtifactId}
            onChange={(e) => setFeatureArtifactId(e.target.value)} style={{ width: 160 }} /></label>
          <label>config_revision_id: <input value={configRevisionId}
            onChange={(e) => setConfigRevisionId(e.target.value)} style={{ width: 220 }}
            placeholder="defaults to config/base.yaml" /></label>
        </div>
        <div className="form-row">
          <button onClick={onEstimate}>Estimate</button>
          <button className="primary" disabled={!foldArtifactId || !featureArtifactId} onClick={onSubmit}>
            Launch training
          </button>
        </div>
        {estimate && (
          <p style={{ fontSize: 13 }}>
            {estimate.total_training_runs} training run(s) ({estimate.seed_count} seed(s) &times;{' '}
            {estimate.variant_count} loss variant(s)), max {estimate.max_epochs} epochs each,
            sequence_length={estimate.sequence_length}, ~{(estimate.estimated_total_checkpoint_bytes / 1024).toFixed(0)} KB
            total checkpoint storage, GPU available: {estimate.gpu_available ? 'yes' : 'no (will train on CPU)'}
          </p>
        )}
        {error && <p style={{ color: 'crimson' }}>{error}</p>}
        {submittedJobIds.length > 0 && (
          <p style={{ fontSize: 13 }}>
            Submitted:{' '}
            {submittedJobIds.map((id, i) => (
              <span key={id}>{i > 0 && ', '}<Link to={`/jobs/${id}`}>{id.slice(0, 8)}</Link></span>
            ))}
          </p>
        )}
      </div>

      {reports.map((report) => (
        <ReportCard key={report.artifact_id} report={report} />
      ))}
      {reports.length === 0 && <p style={{ opacity: 0.6 }}>No CNN-GRU training runs yet.</p>}
    </div>
  )
}
