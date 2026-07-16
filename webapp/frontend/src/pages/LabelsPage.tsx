import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  api,
  type FoldReportOut,
  type LabelDistributionOut,
  type LabelReportOut,
} from '../api'
import { usePolling } from '../hooks/usePolling'

function fmtDate(ms: number): string {
  return new Date(ms).toISOString().slice(0, 10)
}

const SEGMENT_COLORS: Record<string, string> = {
  fit: '#2a78d6',
  inner_calibration: '#1baf7a',
  outer_evaluation: '#eda100',
  holdout: '#898781',
}

function FoldTimeline({ r }: { r: FoldReportOut }) {
  const t0 = r.fold_window.fit_start_ms
  const t1 = r.holdout_end_ms
  const span = t1 - t0
  const seg = (from: number, to: number, name: string, label: string) => (
    <div
      key={name}
      title={`${label}: ${fmtDate(from)} → ${fmtDate(to)}`}
      style={{
        position: 'absolute',
        left: `${((from - t0) / span) * 100}%`,
        width: `${((to - from) / span) * 100}%`,
        top: 0,
        bottom: 0,
        background: SEGMENT_COLORS[name],
        opacity: name === 'holdout' ? 0.55 : 0.9,
      }}
    />
  )
  return (
    <div>
      <div style={{ position: 'relative', height: 22, borderRadius: 4, overflow: 'hidden',
                    background: 'var(--border)' }}>
        {seg(r.fold_window.fit_start_ms, r.fold_window.fit_end_ms, 'fit', 'fit')}
        {seg(r.fold_window.inner_calibration_start_ms, r.fold_window.inner_calibration_end_ms,
             'inner_calibration', 'inner-calibration')}
        {seg(r.fold_window.outer_evaluation_start_ms, r.fold_window.outer_evaluation_end_ms,
             'outer_evaluation', 'outer-evaluation')}
        {seg(r.holdout_start_ms, r.holdout_end_ms, 'holdout', 'HOLDOUT (sealed)')}
      </div>
      <div style={{ display: 'flex', gap: 14, fontSize: 11, marginTop: 4, opacity: 0.8 }}>
        {Object.entries(SEGMENT_COLORS).map(([name, color]) => (
          <span key={name}>
            <span style={{ display: 'inline-block', width: 10, height: 10, background: color,
                           borderRadius: 2, marginRight: 4 }} />
            {name === 'holdout' ? 'holdout (sealed)' : name.replace('_', '-')}
          </span>
        ))}
      </div>
    </div>
  )
}

export default function LabelsPage() {
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [configRevisionId, setConfigRevisionId] = useState('')
  const [foldId, setFoldId] = useState(1)
  const [labelArtifactId, setLabelArtifactId] = useState('')
  const [labelReports, setLabelReports] = useState<LabelReportOut[]>([])
  const [foldReports, setFoldReports] = useState<FoldReportOut[]>([])
  const [distributions, setDistributions] = useState<Record<string, LabelDistributionOut>>({})
  const [submittedJobIds, setSubmittedJobIds] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)

  usePolling(() => {
    api.listLabelReports(symbol).then(setLabelReports).catch((e) => setError(String(e)))
    api.listFoldReports(symbol).then(async (reports) => {
      setFoldReports(reports)
      const dists: Record<string, LabelDistributionOut> = {}
      for (const r of reports) {
        try {
          dists[r.artifact_id] = await api.getLabelDistribution(symbol, r.artifact_id)
        } catch {
          /* distribution may not be readable yet */
        }
      }
      setDistributions(dists)
    }).catch((e) => setError(String(e)))
  }, 6000)

  async function onBuildLabels() {
    setError(null)
    try {
      const job = await api.submitLabelBuild(symbol, configRevisionId || undefined)
      setSubmittedJobIds((prev) => [job.id, ...prev])
    } catch (e) {
      setError(String(e))
    }
  }

  async function onBuildFold() {
    setError(null)
    try {
      const job = await api.submitPurgedFoldBuild(symbol, foldId, labelArtifactId,
                                                   configRevisionId || undefined)
      setSubmittedJobIds((prev) => [job.id, ...prev])
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div>
      <h2>Labels &amp; Folds</h2>
      <p style={{ fontSize: 13, opacity: 0.7 }}>
        Triple-barrier labels are built over the full available range from the actual trade
        path (entry latency + volatility-adjusted barriers with a cost floor). The
        PurgedFoldBuilder then assigns fit / inner-calibration / outer-evaluation / HOLDOUT
        segments by decision time, purges by actual label-end time, and runs fatal
        label-time (28.6) and split-leakage (28.7) gates. The HOLDOUT segment is sealed:
        its label distribution is not retrievable from any API on this page.
      </p>

      <div className="card">
        <h3>Build</h3>
        <div className="form-row">
          <label>symbol: <input value={symbol} onChange={(e) => setSymbol(e.target.value)} style={{ width: 100 }} /></label>
          <label>config_revision_id: <input value={configRevisionId}
            onChange={(e) => setConfigRevisionId(e.target.value)} style={{ width: 280 }}
            placeholder="defaults to config/base.yaml" /></label>
        </div>
        <div className="form-row">
          <button className="primary" onClick={onBuildLabels}>Build labels</button>
        </div>
        <div className="form-row">
          <label>fold_id: <input type="number" min={1} value={foldId}
            onChange={(e) => setFoldId(Number(e.target.value))} style={{ width: 60 }} /></label>
          <label>label_artifact_id: <input value={labelArtifactId}
            onChange={(e) => setLabelArtifactId(e.target.value)} style={{ width: 160 }} /></label>
          <button className="primary" disabled={!labelArtifactId} onClick={onBuildFold}>
            Build purged fold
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

      <div className="card">
        <h3>Label artifacts</h3>
        <table className="data-table">
          <thead>
            <tr><th>artifact_id</th><th>Range</th><th>Decision candles</th><th>Valid</th>
                <th>Same-ms conflicts</th></tr>
          </thead>
          <tbody>
            {labelReports.map((r) => (
              <tr key={r.artifact_id}>
                <td style={{ fontFamily: 'monospace' }}>{r.artifact_id}</td>
                <td>{fmtDate(r.range_start_ms)} &rarr; {fmtDate(r.range_end_ms)}</td>
                <td>{r.decision_candle_count.toLocaleString()}</td>
                <td>{r.valid_label_count.toLocaleString()}</td>
                <td>{r.same_ms_opposite_barrier_count}</td>
              </tr>
            ))}
            {labelReports.length === 0 && (
              <tr><td colSpan={5} style={{ opacity: 0.6 }}>No label artifacts yet.</td></tr>
            )}
          </tbody>
        </table>
      </div>

      {foldReports.map((r) => {
        const dist = distributions[r.artifact_id]
        return (
          <div className="card" key={r.artifact_id}>
            <h3>Fold {r.fold_id} &mdash; artifact {r.artifact_id}</h3>
            <FoldTimeline r={r} />
            <p style={{ fontSize: 13, marginTop: 8 }}>
              Purged:{' '}
              {Object.entries(r.purged_counts).length === 0
                ? 'none'
                : Object.entries(r.purged_counts).map(([k, v]) => `${k}: ${v}`).join(', ')}
              {'  |  '}Leakage gates: <span className="badge badge-succeeded">passed</span>
              {' '}(build fails fatally otherwise)
            </p>
            {dist && (
              <>
                {dist.warnings.length > 0 && (
                  <p style={{ color: '#7a4a00', fontSize: 13 }}>
                    Warnings: {dist.warnings.join('; ')}
                  </p>
                )}
                <table className="data-table">
                  <thead>
                    <tr><th>Segment</th><th>Samples</th><th>P(DOWN)</th><th>P(NEUTRAL)</th><th>P(UP)</th></tr>
                  </thead>
                  <tbody>
                    {Object.entries(dist.segments).map(([seg, s]) => (
                      <tr key={seg}>
                        <td>{seg}</td>
                        <td>{s.count.toLocaleString()}</td>
                        {s.sealed ? (
                          <td colSpan={3}>
                            <span className="badge badge-stale">SEALED (FR-E)</span>
                          </td>
                        ) : (
                          <>
                            <td>{s.p_down !== undefined ? (s.p_down * 100).toFixed(1) + '%' : '-'}</td>
                            <td>{s.p_neutral !== undefined ? (s.p_neutral * 100).toFixed(1) + '%' : '-'}</td>
                            <td>{s.p_up !== undefined ? (s.p_up * 100).toFixed(1) + '%' : '-'}</td>
                          </>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
          </div>
        )
      })}
    </div>
  )
}
