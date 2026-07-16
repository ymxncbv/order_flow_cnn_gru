import { useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type CandleReportOut } from '../api'
import { usePolling } from '../hooks/usePolling'

function monthLabel(year: number, month: number): string {
  return `${year}-${String(month).padStart(2, '0')}`
}

export default function CandlesPage() {
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [startYear, setStartYear] = useState(2021)
  const [startMonth, setStartMonth] = useState(6)
  const [endYear, setEndYear] = useState(2021)
  const [endMonth, setEndMonth] = useState(6)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [submittedJobIds, setSubmittedJobIds] = useState<string[]>([])
  const [reports, setReports] = useState<CandleReportOut[]>([])

  usePolling(() => {
    api.listCandleReports().then(setReports).catch((e) => setError(String(e)))
  }, 4000)

  async function onBuildCandles() {
    setSubmitting(true)
    setError(null)
    try {
      const jobs = await api.submitCandleBuildRange(symbol, startYear, startMonth, endYear, endMonth)
      setSubmittedJobIds((prev) => [...jobs.map((j) => j.id), ...prev])
    } catch (e) {
      setError(String(e))
    } finally {
      setSubmitting(false)
    }
  }

  async function onRebuildEnrichmentCache() {
    setSubmitting(true)
    setError(null)
    try {
      const jobs = await api.submitEnrichmentCacheRebuild(symbol, startYear, startMonth, endYear, endMonth)
      setSubmittedJobIds((prev) => [...jobs.map((j) => j.id), ...prev])
    } catch (e) {
      setError(String(e))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div>
      <h2>Candles</h2>
      <p style={{ fontSize: 13, opacity: 0.7 }}>
        Builds the deduplicated canonical trade view from Bronze, then deterministic 5-minute
        OHLC candles with a complete UTC index (missing candles are marked invalid, never
        zero-filled). The candle table is permanent; the full per-trade enriched view used for
        footprints/labels is an ephemeral cache rebuilt on demand from Bronze + this table.
      </p>

      <div className="card">
        <h3>Build / rebuild</h3>
        <div className="form-row">
          <label>
            symbol: <input value={symbol} onChange={(e) => setSymbol(e.target.value)} style={{ width: 100 }} />
          </label>
        </div>
        <div className="form-row">
          <label>
            start:{' '}
            <input type="number" value={startYear} onChange={(e) => setStartYear(Number(e.target.value))} style={{ width: 70 }} />
            -
            <input type="number" min={1} max={12} value={startMonth} onChange={(e) => setStartMonth(Number(e.target.value))} style={{ width: 50 }} />
          </label>
          <label>
            end:{' '}
            <input type="number" value={endYear} onChange={(e) => setEndYear(Number(e.target.value))} style={{ width: 70 }} />
            -
            <input type="number" min={1} max={12} value={endMonth} onChange={(e) => setEndMonth(Number(e.target.value))} style={{ width: 50 }} />
          </label>
        </div>
        <div className="form-row">
          <button className="primary" disabled={submitting} onClick={onBuildCandles}>
            Build candles
          </button>
          <button disabled={submitting} onClick={onRebuildEnrichmentCache}>
            Rebuild enrichment cache
          </button>
        </div>
        {error && <p style={{ color: 'crimson' }}>{error}</p>}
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
        <h3>Data-quality report</h3>
        <table className="data-table">
          <thead>
            <tr>
              <th>Month</th>
              <th>Slots (valid / invalid / total)</th>
              <th>Invalid reasons</th>
              <th>Dedup (exact / conflicting)</th>
              <th>Invariants</th>
            </tr>
          </thead>
          <tbody>
            {reports.map((r) => (
              <tr key={`${r.symbol}-${r.year}-${r.month}`}>
                <td>{monthLabel(r.year, r.month)}</td>
                <td>
                  {r.valid_candle_count.toLocaleString()} / {r.invalid_candle_count.toLocaleString()} / {r.total_candle_slots.toLocaleString()}
                </td>
                <td style={{ fontSize: 12 }}>
                  {Object.entries(r.invalid_reason_counts).length === 0
                    ? '-'
                    : Object.entries(r.invalid_reason_counts)
                        .map(([reason, count]) => `${reason}: ${count}`)
                        .join(', ')}
                </td>
                <td>{r.exact_duplicates_collapsed} / {r.conflicting_duplicate_count}</td>
                <td>
                  {r.invariant_violations.length === 0 ? (
                    <span className="badge badge-succeeded">pass</span>
                  ) : (
                    <span className="badge badge-failed" title={r.invariant_violations.join('; ')}>
                      {r.invariant_violations.length} violation(s)
                    </span>
                  )}
                </td>
              </tr>
            ))}
            {reports.length === 0 && (
              <tr>
                <td colSpan={5} style={{ opacity: 0.6 }}>
                  No candle builds yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}
