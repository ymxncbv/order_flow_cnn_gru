import { useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type FundingManifestOut } from '../api'
import { usePolling } from '../hooks/usePolling'

function fmtDate(ms: number): string {
  return new Date(ms).toISOString().slice(0, 10)
}

export default function FundingPage() {
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [startMs, setStartMs] = useState('')
  const [endMs, setEndMs] = useState('')
  const [manifests, setManifests] = useState<FundingManifestOut[]>([])
  const [submittedJobIds, setSubmittedJobIds] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)

  usePolling(() => {
    api.listFundingManifests(symbol).then(setManifests).catch((e) => setError(String(e)))
  }, 8000)

  async function onSubmit() {
    setError(null)
    try {
      const job = await api.submitFundingIngest(symbol, Number(startMs), Number(endMs))
      setSubmittedJobIds((prev) => [job.id, ...prev])
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div>
      <h2>Funding (FR-F)</h2>
      <p style={{ fontSize: 13, opacity: 0.7 }}>
        HistoricalFundingRateDownloader: genuinely historical funding payments from Binance's
        public funding-rate history endpoint - not a prediction (systemplan.txt explicitly
        excludes funding-rate prediction from V1). Backtest reports check coverage against
        these ingested ranges directly (never a static "enabled" flag) to decide whether
        funding cost is reported as historically observed or a configured conservative
        allowance.
      </p>

      <div className="card">
        <h3>Ingest</h3>
        <div className="form-row">
          <label>symbol: <input value={symbol} onChange={(e) => setSymbol(e.target.value)} style={{ width: 100 }} /></label>
          <label>start_ms: <input value={startMs} onChange={(e) => setStartMs(e.target.value)} style={{ width: 160 }} /></label>
          <label>end_ms: <input value={endMs} onChange={(e) => setEndMs(e.target.value)} style={{ width: 160 }} /></label>
          <button className="primary" disabled={!startMs || !endMs} onClick={onSubmit}>Ingest</button>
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
        <h3>Ingested ranges</h3>
        <table className="data-table">
          <thead>
            <tr><th>artifact_id</th><th>Range</th><th>Rows</th><th>Min funding time</th><th>Max funding time</th></tr>
          </thead>
          <tbody>
            {manifests.map((m) => (
              <tr key={m.artifact_id}>
                <td style={{ fontFamily: 'monospace' }}>{m.artifact_id}</td>
                <td>{fmtDate(m.range_start_ms)} &rarr; {fmtDate(m.range_end_ms)}</td>
                <td>{m.row_count}</td>
                <td>{m.min_funding_time_ms ? fmtDate(m.min_funding_time_ms) : '-'}</td>
                <td>{m.max_funding_time_ms ? fmtDate(m.max_funding_time_ms) : '-'}</td>
              </tr>
            ))}
            {manifests.length === 0 && (
              <tr><td colSpan={5} style={{ opacity: 0.6 }}>No funding data ingested yet.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}
