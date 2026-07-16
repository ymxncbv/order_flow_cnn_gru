import { useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type BaselineReportOut, type ExperimentReportOut } from '../api'
import { usePolling } from '../hooks/usePolling'

const KIND_LABEL: Record<string, string> = {
  no_skill: 'No-skill',
  linear: 'Linear',
  neural: 'Neural',
}

function fmtPct(x: number): string {
  return (x * 100).toFixed(1) + '%'
}

function fmt(x: number, digits = 3): string {
  return Number.isFinite(x) ? x.toFixed(digits) : 'n/a'
}

function BaselineTable({ report }: { report: ExperimentReportOut }) {
  const bestBalancedAcc = Math.max(...report.baselines.map((b) => b.outer_evaluation_metrics.balanced_accuracy))
  return (
    <div style={{ overflowX: 'auto' }}>
      <table className="data-table">
        <thead>
          <tr>
            <th>Baseline</th>
            <th>Kind</th>
            <th>Accuracy</th>
            <th>Balanced acc.</th>
            <th>Macro F1</th>
            <th>Log loss</th>
            <th>Brier</th>
            <th>ECE</th>
            <th>Macro AUC (OvR)</th>
          </tr>
        </thead>
        <tbody>
          {report.baselines.map((b: BaselineReportOut) => {
            const m = b.outer_evaluation_metrics
            const isBest = m.balanced_accuracy === bestBalancedAcc
            return (
              <tr key={b.name} style={isBest ? { fontWeight: 600 } : undefined}>
                <td>{b.name}</td>
                <td>{KIND_LABEL[b.kind] ?? b.kind}</td>
                <td>{fmtPct(m.accuracy)}</td>
                <td>{fmtPct(m.balanced_accuracy)}</td>
                <td>{fmt(m.macro_f1)}</td>
                <td>{fmt(m.multiclass_log_loss)}</td>
                <td>{fmt(m.brier_score)}</td>
                <td>{fmt(m.expected_calibration_error)}</td>
                <td>{fmt(m.macro_roc_auc_ovr)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

export default function ExperimentsPage() {
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [foldArtifactId, setFoldArtifactId] = useState('')
  const [featureArtifactId, setFeatureArtifactId] = useState('')
  const [configRevisionId, setConfigRevisionId] = useState('')
  const [reports, setReports] = useState<ExperimentReportOut[]>([])
  const [submittedJobIds, setSubmittedJobIds] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)

  usePolling(() => {
    api.listExperimentReports(symbol).then(setReports).catch((e) => setError(String(e)))
  }, 6000)

  async function onSubmit() {
    setError(null)
    try {
      const job = await api.submitBaselineRun(symbol, foldArtifactId, featureArtifactId,
                                               configRevisionId || undefined)
      setSubmittedJobIds((prev) => [job.id, ...prev])
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div>
      <h2>Experiments</h2>
      <p style={{ fontSize: 13, opacity: 0.7 }}>
        BaselineTrainer (systemplan.txt 22.1-22.5): no-skill baselines, scalar/footprint
        logistic regression, and one-candle MLP/CNN, all evaluated on the outer-evaluation
        segment only. Early stopping for the neural baselines is fit strictly on
        inner-calibration (FR-D) - outer-evaluation numbers below are the only reported
        comparison surface. Three classes do not imply a 33% no-skill baseline unless they are
        exactly balanced (22.1): compare the no-skill rows against the training-set class
        frequency, not against 1/3.
      </p>

      <div className="card">
        <h3>Run baselines</h3>
        <div className="form-row">
          <label>symbol: <input value={symbol} onChange={(e) => setSymbol(e.target.value)} style={{ width: 100 }} /></label>
          <label>fold_artifact_id: <input value={foldArtifactId}
            onChange={(e) => setFoldArtifactId(e.target.value)} style={{ width: 160 }} /></label>
          <label>feature_artifact_id: <input value={featureArtifactId}
            onChange={(e) => setFeatureArtifactId(e.target.value)} style={{ width: 160 }} /></label>
        </div>
        <div className="form-row">
          <label>config_revision_id: <input value={configRevisionId}
            onChange={(e) => setConfigRevisionId(e.target.value)} style={{ width: 280 }}
            placeholder="defaults to config/base.yaml" /></label>
          <button className="primary" disabled={!foldArtifactId || !featureArtifactId} onClick={onSubmit}>
            Run baselines
          </button>
        </div>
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
        <div className="card" key={report.artifact_id}>
          <h3>Fold {report.fold_id} &mdash; experiment {report.artifact_id}</h3>
          <p style={{ fontSize: 13, opacity: 0.75 }}>
            fold_artifact={report.fold_artifact_id} &nbsp;|&nbsp; feature_artifact={report.feature_artifact_id}
            &nbsp;|&nbsp; seed={report.seed} &nbsp;|&nbsp; rows: fit={report.segment_row_counts.fit},
            inner={report.segment_row_counts.inner_calibration}, outer={report.segment_row_counts.outer_evaluation}
          </p>
          <BaselineTable report={report} />
        </div>
      ))}
      {reports.length === 0 && (
        <p style={{ opacity: 0.6 }}>No baseline experiments yet.</p>
      )}
    </div>
  )
}
