import { useState } from 'react'
import { useParams, Link } from 'react-router-dom'
import { api, type JobOut, type LogLine } from '../api'
import { usePolling } from '../hooks/usePolling'

const TERMINAL_STATES = new Set(['SUCCEEDED', 'FAILED', 'CANCELLED'])

export default function JobDetailPage() {
  const { jobId } = useParams<{ jobId: string }>()
  const [job, setJob] = useState<JobOut | null>(null)
  const [log, setLog] = useState<LogLine[]>([])
  const [error, setError] = useState<string | null>(null)

  const isTerminal = job ? TERMINAL_STATES.has(job.state) : false

  usePolling(
    () => {
      if (!jobId) return
      api.getJob(jobId).then(setJob).catch((e) => setError(String(e)))
      api.getJobLog(jobId).then(setLog).catch(() => {})
    },
    1500,
    !isTerminal,
  )

  async function onCancel() {
    if (!jobId) return
    try {
      await api.cancelJob(jobId)
      setJob(await api.getJob(jobId))
    } catch (e) {
      setError(String(e))
    }
  }

  if (!job) {
    return (
      <div>
        <Link to="/">&larr; Jobs</Link>
        <p>Loading...</p>
        {error && <p style={{ color: 'crimson' }}>{error}</p>}
      </div>
    )
  }

  const pct = job.progress_total > 0 ? (100 * job.progress_current) / job.progress_total : 0

  return (
    <div>
      <Link to="/">&larr; Jobs</Link>
      <h2>
        Job {job.id.slice(0, 8)} <span className={`badge badge-${job.state.toLowerCase()}`}>{job.state}</span>
      </h2>

      <div className="card">
        <table className="data-table">
          <tbody>
            <tr><th>Type</th><td>{job.job_type}</td></tr>
            <tr><th>Resource class</th><td>{job.resource_class}</td></tr>
            <tr><th>Idempotency key</th><td style={{ fontFamily: 'monospace', fontSize: 12 }}>{job.idempotency_key}</td></tr>
            <tr><th>Output version</th><td>{job.output_version ?? '-'}</td></tr>
            <tr><th>Created</th><td>{new Date(job.created_at + 'Z').toLocaleString()}</td></tr>
            <tr><th>Started</th><td>{job.started_at ? new Date(job.started_at + 'Z').toLocaleString() : '-'}</td></tr>
            <tr><th>Finished</th><td>{job.finished_at ? new Date(job.finished_at + 'Z').toLocaleString() : '-'}</td></tr>
            <tr><th>Heartbeat</th><td>{job.heartbeat_at ? new Date(job.heartbeat_at + 'Z').toLocaleString() : '-'}</td></tr>
            {job.error_message && <tr><th>Error</th><td style={{ color: 'crimson' }}>{job.error_message}</td></tr>}
          </tbody>
        </table>

        <div style={{ margin: '12px 0' }}>
          <div className="progress-bar">
            <div style={{ width: `${pct}%` }} />
          </div>
          <small>{job.progress_current} / {job.progress_total}</small>
        </div>

        {(job.state === 'QUEUED' || job.state === 'RUNNING') && (
          <button className="danger" onClick={onCancel}>
            Cancel
          </button>
        )}
      </div>

      <h3>Log</h3>
      <div className="log-lines">
        {log.length === 0 && <div style={{ opacity: 0.5 }}>No log lines yet.</div>}
        {log.map((line, i) => (
          <div key={i}>
            [{line.ts}] {line.level.toUpperCase()} {line.message}
            {Object.keys(line)
              .filter((k) => !['ts', 'level', 'message'].includes(k))
              .map((k) => ` ${k}=${JSON.stringify(line[k])}`)
              .join('')}
          </div>
        ))}
      </div>
    </div>
  )
}
