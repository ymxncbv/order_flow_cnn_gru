import { useState } from 'react'
import { api, type InterpretabilityReportOut } from '../api'
import { usePolling } from '../hooks/usePolling'
import PDPLineChart from '../components/PDPLineChart'

const CLASS_COLORS: Record<string, string> = {
  UP: '#1baf7a', DOWN: '#c73534', NEUTRAL: '#888',
}

function fmt(x: number, digits = 4): string {
  return Number.isFinite(x) ? x.toFixed(digits) : 'n/a'
}

function BarList({ items, positiveLabel }: { items: [string, number][]; positiveLabel: string }) {
  const maxAbs = Math.max(0.0001, ...items.map(([, v]) => Math.abs(v)))
  return (
    <div style={{ fontSize: 12 }}>
      {items.map(([name, value]) => (
        <div key={name} style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 3 }}>
          <div style={{ width: 180, fontFamily: 'monospace', textAlign: 'right', flexShrink: 0 }}>{name}</div>
          <div style={{ flex: 1, background: 'var(--border)', height: 14, position: 'relative', borderRadius: 2 }}>
            <div
              style={{
                width: `${(Math.abs(value) / maxAbs) * 100}%`, height: '100%', borderRadius: 2,
                background: value >= 0 ? '#2a78d6' : '#c73534',
              }}
            />
          </div>
          <div style={{ width: 70, flexShrink: 0 }}>{fmt(value)}</div>
        </div>
      ))}
      <p style={{ fontSize: 11, opacity: 0.6, marginTop: 6 }}>
        {positiveLabel} - larger bars mean the model relied on that piece of information more.
      </p>
    </div>
  )
}

function ReportDetail({ report }: { report: InterpretabilityReportOut }) {
  const [selectedFeature, setSelectedFeature] = useState<string>(
    Object.keys(report.partial_dependence)[0] ?? '',
  )
  const scalarRanked = Object.entries(report.scalar_feature_ablation).sort((a, b) => b[1] - a[1])
  const timestepItems: [string, number][] = report.timestep_ablation.map((v, i) => [`t-${report.timestep_ablation.length - 1 - i}`, v])
  const pdp = report.partial_dependence[selectedFeature]

  return (
    <div className="card">
      <h3>
        {report.cnn_gru_artifact_id} / {report.variant} / seed={report.seed} (seq={report.sequence_length})
      </h3>
      <p style={{ fontSize: 12, opacity: 0.75 }}>
        n_outer_samples={report.n_outer_samples} &nbsp;|&nbsp; temperature={fmt(report.temperature, 3)}
        &nbsp;|&nbsp; fold_artifact={report.fold_artifact_id} &nbsp;|&nbsp; feature_artifact={report.feature_artifact_id}
      </p>

      <h4 style={{ marginTop: 12, marginBottom: 4 }}>Scalar feature ablation importance</h4>
      <BarList items={scalarRanked} positiveLabel="delta log-loss when that feature is replaced with its median" />

      <h4 style={{ marginTop: 12, marginBottom: 4 }}>Timestep ablation (how far back the lookback matters)</h4>
      <BarList items={timestepItems} positiveLabel="delta log-loss when that candle in the sequence is neutralized (t-0 = the decision candle)" />

      <h4 style={{ marginTop: 12, marginBottom: 4 }}>Partial dependence</h4>
      <div className="form-row">
        <label>feature:{' '}
          <select value={selectedFeature} onChange={(e) => setSelectedFeature(e.target.value)}>
            {Object.keys(report.partial_dependence).map((name) => (
              <option key={name} value={name}>{name}</option>
            ))}
          </select>
        </label>
      </div>
      {pdp && (
        <PDPLineChart
          gridValues={pdp.grid_values}
          series={report.class_order.map((name) => ({
            name, color: CLASS_COLORS[name] ?? '#2a78d6', values: pdp.mean_proba[name] ?? [],
          }))}
        />
      )}
      <p style={{ fontSize: 11, opacity: 0.6 }}>
        Sweeps this feature's value at the decision candle across its real observed range
        (holding every other value, for every sample, at its real value) and plots the average
        predicted probability per class.
      </p>
    </div>
  )
}

export default function InterpretabilityPage() {
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [foldArtifactId, setFoldArtifactId] = useState('')
  const [featureArtifactId, setFeatureArtifactId] = useState('')
  const [cnnGruArtifactId, setCnnGruArtifactId] = useState('')
  const [variant, setVariant] = useState('unweighted')
  const [seed, setSeed] = useState('11')
  const [sequenceLength, setSequenceLength] = useState('32')
  const [configRevisionId, setConfigRevisionId] = useState('')
  const [reports, setReports] = useState<InterpretabilityReportOut[]>([])
  const [submittedJobIds, setSubmittedJobIds] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)

  function refresh() {
    api.listInterpretabilityReports(symbol).then(setReports).catch((e) => setError(String(e)))
  }

  usePolling(refresh, 10000)

  async function onSubmit() {
    setError(null)
    try {
      const job = await api.submitInterpretabilityRun({
        symbol, fold_artifact_id: foldArtifactId, feature_artifact_id: featureArtifactId,
        cnn_gru_artifact_id: cnnGruArtifactId, variant, seed: Number(seed),
        sequence_length: Number(sequenceLength), config_revision_id: configRevisionId || undefined,
      })
      setSubmittedJobIds((prev) => [job.id, ...prev])
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div>
      <h2>Model Interpretability</h2>
      <p style={{ fontSize: 13, opacity: 0.7 }}>
        Ablation importance and partial dependence against an already-trained CNN-GRU
        checkpoint's real outer-evaluation segment - inference only, never refits or retrains
        anything, and never touches HOLDOUT.
      </p>

      <div className="card">
        <h3>Run interpretability</h3>
        <div className="form-row">
          <label>symbol: <input value={symbol} onChange={(e) => setSymbol(e.target.value)} style={{ width: 100 }} /></label>
          <label>fold_artifact_id: <input value={foldArtifactId}
            onChange={(e) => setFoldArtifactId(e.target.value)} style={{ width: 140 }} /></label>
          <label>feature_artifact_id: <input value={featureArtifactId}
            onChange={(e) => setFeatureArtifactId(e.target.value)} style={{ width: 140 }} /></label>
          <label>cnn_gru_artifact_id: <input value={cnnGruArtifactId}
            onChange={(e) => setCnnGruArtifactId(e.target.value)} style={{ width: 140 }} /></label>
        </div>
        <div className="form-row">
          <label>variant:{' '}
            <select value={variant} onChange={(e) => setVariant(e.target.value)}>
              <option value="unweighted">unweighted</option>
              <option value="weighted">weighted</option>
            </select>
          </label>
          <label>seed: <input value={seed} onChange={(e) => setSeed(e.target.value)} style={{ width: 60 }} /></label>
          <label>sequence_length: <input value={sequenceLength}
            onChange={(e) => setSequenceLength(e.target.value)} style={{ width: 60 }} /></label>
          <label>config_revision_id: <input value={configRevisionId}
            onChange={(e) => setConfigRevisionId(e.target.value)} style={{ width: 200 }}
            placeholder="defaults to config/base.yaml" /></label>
          <button className="primary"
            disabled={!foldArtifactId || !featureArtifactId || !cnnGruArtifactId}
            onClick={onSubmit}>
            Run
          </button>
        </div>
        {error && <p style={{ color: 'crimson' }}>{error}</p>}
        {submittedJobIds.length > 0 && (
          <p style={{ fontSize: 13 }}>Submitted: {submittedJobIds.map((id) => id.slice(0, 8)).join(', ')}</p>
        )}
      </div>

      <h3>Reports</h3>
      {reports.length === 0 && <p style={{ opacity: 0.6 }}>No interpretability reports yet.</p>}
      {reports.map((r) => <ReportDetail key={r.artifact_id} report={r} />)}
    </div>
  )
}
