import { useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type FeatureReportOut, type FootprintHeatmapOut, type WindowPlanOut } from '../api'
import { usePolling } from '../hooks/usePolling'
import FootprintHeatmap from '../components/FootprintHeatmap'

function fmtDate(ms: number): string {
  return new Date(ms).toISOString().slice(0, 10)
}

export default function FeaturesPage() {
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [configRevisionId, setConfigRevisionId] = useState('')
  const [plan, setPlan] = useState<WindowPlanOut | null>(null)
  const [reports, setReports] = useState<FeatureReportOut[]>([])
  const [error, setError] = useState<string | null>(null)
  const [submittedJobIds, setSubmittedJobIds] = useState<string[]>([])
  const [selected, setSelected] = useState<{ artifactId: string; foldId: number } | null>(null)
  const [heatmap, setHeatmap] = useState<FootprintHeatmapOut | null>(null)
  const [channel, setChannel] = useState<'volume' | 'delta'>('volume')
  const [piResult, setPiResult] = useState<Record<string, unknown> | null>(null)

  async function loadPlan() {
    try {
      const p = await api.getWindowPlan(symbol, configRevisionId || undefined)
      setPlan(p)
    } catch (e) {
      setError(String(e))
    }
  }

  usePolling(() => {
    loadPlan()
    api.listFeatureReports(symbol).then(setReports).catch((e) => setError(String(e)))
  }, 5000)

  async function onBuild(foldId: number) {
    setError(null)
    try {
      const job = await api.submitFeatureBuild(symbol, foldId, configRevisionId || undefined)
      setSubmittedJobIds((prev) => [job.id, ...prev])
    } catch (e) {
      setError(String(e))
    }
  }

  async function onCheckPrefixInvariance(r: FeatureReportOut) {
    setError(null)
    try {
      const job = await api.submitPrefixInvarianceCheck(symbol, r.artifact_id)
      setSubmittedJobIds((prev) => [job.id, ...prev])
    } catch (e) {
      setError(String(e))
    }
  }

  async function onViewHeatmap(r: FeatureReportOut) {
    setSelected({ artifactId: r.artifact_id, foldId: r.fold_id })
    setHeatmap(null)
    setPiResult(null)
    try {
      const h = await api.getFootprintHeatmap(symbol, r.artifact_id, 300)
      setHeatmap(h)
      const pi = await api.getPrefixInvarianceReport(symbol, r.artifact_id)
      setPiResult(pi as unknown as Record<string, unknown>)
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div>
      <h2>Features</h2>
      <p style={{ fontSize: 13, opacity: 0.7 }}>
        ChronologicalWindowPlanner produces provisional fit/inner-calibration/outer-evaluation
        windows per fold, plus a sealed final-holdout range. R and the scalar scaler are fit on
        each fold's fit window only, then applied to footprints/scalars across the whole fold.
        The holdout range is never buildable from this page - only folds returned by the plan
        can be targeted.
      </p>

      <div className="card">
        <h3>Window plan</h3>
        <div className="form-row">
          <label>
            symbol: <input value={symbol} onChange={(e) => setSymbol(e.target.value)} style={{ width: 100 }} />
          </label>
          <label>
            config_revision_id (optional):{' '}
            <input value={configRevisionId} onChange={(e) => setConfigRevisionId(e.target.value)} style={{ width: 280 }}
                   placeholder="defaults to config/base.yaml" />
          </label>
          <button onClick={loadPlan}>Refresh</button>
        </div>
        {error && <p style={{ color: 'crimson' }}>{error}</p>}
        {plan && (
          <>
            <p style={{ fontSize: 13 }}>
              Available: {fmtDate(plan.earliest_available_ms)} &rarr; {fmtDate(plan.latest_available_ms)}
              {'  |  '}
              <strong>Holdout (sealed):</strong> {fmtDate(plan.holdout_start_ms)} &rarr; {fmtDate(plan.holdout_end_ms)}
            </p>
            {plan.insufficient_data_reason && (
              <p style={{ color: '#7a5a00', fontSize: 13 }}>{plan.insufficient_data_reason}</p>
            )}
            <table className="data-table">
              <thead>
                <tr>
                  <th>Fold</th><th>Fit</th><th>Inner-calib</th><th>Outer-eval</th><th></th>
                </tr>
              </thead>
              <tbody>
                {plan.folds.map((f) => (
                  <tr key={f.fold_id}>
                    <td>{f.fold_id}</td>
                    <td>{fmtDate(f.fit_start_ms)} &rarr; {fmtDate(f.fit_end_ms)}</td>
                    <td>{fmtDate(f.inner_calibration_start_ms)} &rarr; {fmtDate(f.inner_calibration_end_ms)}</td>
                    <td>{fmtDate(f.outer_evaluation_start_ms)} &rarr; {fmtDate(f.outer_evaluation_end_ms)}</td>
                    <td><button className="primary" onClick={() => onBuild(f.fold_id)}>Build features</button></td>
                  </tr>
                ))}
                {plan.folds.length === 0 && (
                  <tr><td colSpan={5} style={{ opacity: 0.6 }}>No folds formable with current data/config.</td></tr>
                )}
              </tbody>
            </table>
          </>
        )}
        {submittedJobIds.length > 0 && (
          <p style={{ fontSize: 13 }}>
            Submitted jobs:{' '}
            {submittedJobIds.map((id, i) => (
              <span key={id}>
                {i > 0 && ', '}
                <Link to={`/jobs/${id}`}>{id.slice(0, 8)}</Link>
              </span>
            ))}
          </p>
        )}
      </div>

      <div className="card">
        <h3>Built folds</h3>
        <table className="data-table">
          <thead>
            <tr>
              <th>Fold</th><th>artifact_id</th><th>feature_version</th><th>R (bps)</th><th>Candles used for R</th><th></th>
            </tr>
          </thead>
          <tbody>
            {reports.map((r) => (
              <tr key={r.artifact_id}>
                <td>{r.fold_id}</td>
                <td style={{ fontFamily: 'monospace' }}>{r.artifact_id}</td>
                <td style={{ fontFamily: 'monospace' }}>{r.feature_version}</td>
                <td>{r.grid_calibration.range_bps}</td>
                <td>{r.grid_calibration.candle_count_used.toLocaleString()}</td>
                <td>
                  <button onClick={() => onViewHeatmap(r)}>View</button>{' '}
                  <button onClick={() => onCheckPrefixInvariance(r)}>Check prefix-invariance</button>
                </td>
              </tr>
            ))}
            {reports.length === 0 && (
              <tr><td colSpan={6} style={{ opacity: 0.6 }}>No feature builds yet.</td></tr>
            )}
          </tbody>
        </table>
      </div>

      {selected && (
        <div className="card">
          <h3>Fold {selected.foldId} &mdash; artifact {selected.artifactId}</h3>

          {piResult && (
            <p style={{ fontSize: 13 }}>
              Prefix-invariance:{' '}
              {piResult.passed ? (
                <span className="badge badge-succeeded">pass</span>
              ) : (
                <span className="badge badge-failed">
                  {piResult.error ? String(piResult.error) : 'FAILED'}
                </span>
              )}
              {' '}(cutoffs: {JSON.stringify(piResult.cutoff_indices)})
            </p>
          )}

          <div className="form-row">
            <button onClick={() => setChannel('volume')} disabled={channel === 'volume'}>volume_shape</button>
            <button onClick={() => setChannel('delta')} disabled={channel === 'delta'}>delta_shape</button>
          </div>
          {heatmap ? (
            <>
              <p style={{ fontSize: 12, opacity: 0.6 }}>
                showing {heatmap.sampled_candles} of {heatmap.total_candles} candles (downsampled)
              </p>
              <FootprintHeatmap data={heatmap} channel={channel} />
            </>
          ) : (
            <p>Loading heatmap...</p>
          )}
        </div>
      )}
    </div>
  )
}
