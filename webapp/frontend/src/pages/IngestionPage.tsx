import { useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type ManifestOut } from '../api'
import { usePolling } from '../hooks/usePolling'

function formatBytes(bytes: number): string {
  if (bytes === 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  const i = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)))
  return `${(bytes / 1024 ** i).toFixed(2)} ${units[i]}`
}

function monthLabel(year: number, month: number): string {
  return `${year}-${String(month).padStart(2, '0')}`
}

export default function IngestionPage() {
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [startYear, setStartYear] = useState(2021)
  const [startMonth, setStartMonth] = useState(6)
  const [endYear, setEndYear] = useState(2021)
  const [endMonth, setEndMonth] = useState(6)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [submittedJobIds, setSubmittedJobIds] = useState<string[]>([])
  const [manifests, setManifests] = useState<ManifestOut[]>([])

  usePolling(() => {
    api.listManifests().then(setManifests).catch((e) => setError(String(e)))
  }, 4000)

  async function onSubmit() {
    setSubmitting(true)
    setError(null)
    try {
      const jobs = await api.submitIngestionRange(symbol, startYear, startMonth, endYear, endMonth)
      setSubmittedJobIds((prev) => [...jobs.map((j) => j.id), ...prev])
    } catch (e) {
      setError(String(e))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div>
      <h2>Ingestion</h2>
      <p style={{ fontSize: 13, opacity: 0.7 }}>
        Downloads Binance monthly aggTrades archives, verifies the official checksum, converts
        to a lossless Bronze partition, then deletes the raw ZIP (FR-A). Nothing is published
        until the Bronze partition has been reopened, validated, and hashed.
      </p>

      <div className="card">
        <h3>Submit month range</h3>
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
          <button className="primary" disabled={submitting} onClick={onSubmit}>
            Submit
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
        <h3>Manifests</h3>
        <table className="data-table">
          <thead>
            <tr>
              <th>Month</th>
              <th>Checksum</th>
              <th>Rows (source / bronze)</th>
              <th>Dup (exact / conflicting)</th>
              <th>Min timestamp</th>
              <th>Min-ts check</th>
              <th>Size</th>
            </tr>
          </thead>
          <tbody>
            {manifests.map((m) => (
              <tr key={`${m.symbol}-${m.year}-${m.month}-${m.actual_sha256}`}>
                <td>{monthLabel(m.year, m.month)}</td>
                <td>
                  <span className={`badge badge-${m.checksum_valid ? 'succeeded' : 'failed'}`}>
                    {m.checksum_valid ? 'valid' : 'INVALID'}
                  </span>
                </td>
                <td>{m.source_data_row_count.toLocaleString()} / {m.bronze_row_count.toLocaleString()}</td>
                <td>{m.exact_duplicate_count} / {m.conflicting_duplicate_count}</td>
                <td>{new Date(m.minimum_timestamp_ms).toISOString()}</td>
                <td>{m.expected_min_timestamp_check ?? '-'}</td>
                <td>{formatBytes(m.file_size_bytes)}</td>
              </tr>
            ))}
            {manifests.length === 0 && (
              <tr>
                <td colSpan={7} style={{ opacity: 0.6 }}>
                  No ingested months yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}
