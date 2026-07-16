import { useState } from 'react'
import { api, type StorageReportOut } from '../api'
import { usePolling } from '../hooks/usePolling'

function formatBytes(bytes: number): string {
  if (bytes === 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  const i = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)))
  return `${(bytes / 1024 ** i).toFixed(2)} ${units[i]}`
}

export default function StoragePage() {
  const [report, setReport] = useState<StorageReportOut | null>(null)
  const [cleanupResult, setCleanupResult] = useState<string[] | null>(null)
  const [error, setError] = useState<string | null>(null)

  usePolling(() => {
    api.storageUsage().then(setReport).catch((e) => setError(String(e)))
  }, 5000)

  async function onCleanup(dryRun: boolean) {
    try {
      const res = await api.storageCleanup(dryRun)
      setCleanupResult(res.removed)
      if (!dryRun) {
        setReport(await api.storageUsage())
      }
    } catch (e) {
      setError(String(e))
    }
  }

  if (!report) {
    return <p>Loading...</p>
  }

  const permanentBytes = report.tiers.filter((t) => t.permanent).reduce((a, t) => a + t.bytes_used, 0)
  const ephemeralBytes = report.tiers.filter((t) => !t.permanent).reduce((a, t) => a + t.bytes_used, 0)
  const belowReserve = report.free_bytes < report.safety_reserve_bytes

  return (
    <div>
      <h2>Storage</h2>
      {error && <p style={{ color: 'crimson' }}>{error}</p>}

      <div className="card">
        <h3>Disk</h3>
        <table className="data-table">
          <tbody>
            <tr><th>Free</th><td>{formatBytes(report.free_bytes)}</td></tr>
            <tr><th>Used</th><td>{formatBytes(report.used_bytes)}</td></tr>
            <tr><th>Total</th><td>{formatBytes(report.total_bytes)}</td></tr>
            <tr><th>Safety reserve</th><td>{formatBytes(report.safety_reserve_bytes)}</td></tr>
          </tbody>
        </table>
        {belowReserve && (
          <p style={{ color: 'crimson', fontWeight: 600 }}>
            Free space is below the configured safety reserve. New downloads/jobs will be
            refused by the preflight check (FR-B).
          </p>
        )}
      </div>

      <div className="card">
        <h3>Tiers</h3>
        <p style={{ fontSize: 13, opacity: 0.7 }}>
          Permanent: {formatBytes(permanentBytes)} &middot; Ephemeral/cache: {formatBytes(ephemeralBytes)}
        </p>
        <table className="data-table">
          <thead>
            <tr><th>Tier</th><th>Size</th><th>Kind</th></tr>
          </thead>
          <tbody>
            {report.tiers.map((t) => (
              <tr key={t.tier}>
                <td style={{ fontFamily: 'monospace' }}>{t.tier}</td>
                <td>{formatBytes(t.bytes_used)}</td>
                <td>{t.permanent ? 'permanent' : 'ephemeral'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card">
        <h3>Cleanup ephemeral tiers</h3>
        <p style={{ fontSize: 13, opacity: 0.7 }}>
          Deletes everything under scratch/silver (rebuildable from Bronze). Never touches
          permanent tiers.
        </p>
        <div className="form-row">
          <button onClick={() => onCleanup(true)}>Dry run</button>
          <button className="danger" onClick={() => onCleanup(false)}>
            Delete now
          </button>
        </div>
        {cleanupResult && (
          <div className="log-lines">
            {cleanupResult.length === 0
              ? 'Nothing to clean up.'
              : cleanupResult.map((p, i) => <div key={i}>{p}</div>)}
          </div>
        )}
      </div>
    </div>
  )
}
