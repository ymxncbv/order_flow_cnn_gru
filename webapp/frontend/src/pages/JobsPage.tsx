import { useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type JobOut } from '../api'
import { usePolling } from '../hooks/usePolling'

function StateBadge({ state }: { state: string }) {
  return <span className={`badge badge-${state.toLowerCase()}`}>{state}</span>
}

export default function JobsPage() {
  const [jobs, setJobs] = useState<JobOut[]>([])
  const [duration, setDuration] = useState(8)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  usePolling(() => {
    api.listJobs().then(setJobs).catch((e) => setError(String(e)))
  }, 2000)

  async function submitDummyJob() {
    setSubmitting(true)
    setError(null)
    try {
      await api.submitJob('dummy_job', { duration_seconds: duration })
      const refreshed = await api.listJobs()
      setJobs(refreshed)
    } catch (e) {
      setError(String(e))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div>
      <h2>Jobs</h2>

      <div className="card">
        <h3>Submit dummy job</h3>
        <p style={{ opacity: 0.7, fontSize: 13 }}>
          Milestone 0 verification task. Real pipeline job types (ingestion, feature build,
          training, ...) are added in later milestones.
        </p>
        <div className="form-row">
          <label>
            duration_seconds:{' '}
            <input
              type="number"
              min={1}
              max={120}
              value={duration}
              onChange={(e) => setDuration(Number(e.target.value))}
              style={{ width: 80 }}
            />
          </label>
          <button className="primary" disabled={submitting} onClick={submitDummyJob}>
            Submit
          </button>
        </div>
        {error && <p style={{ color: 'crimson' }}>{error}</p>}
      </div>

      <table className="data-table">
        <thead>
          <tr>
            <th>Job</th>
            <th>Type</th>
            <th>Resource</th>
            <th>State</th>
            <th>Progress</th>
            <th>Created</th>
          </tr>
        </thead>
        <tbody>
          {jobs.map((j) => (
            <tr key={j.id}>
              <td>
                <Link to={`/jobs/${j.id}`}>{j.id.slice(0, 8)}</Link>
              </td>
              <td>{j.job_type}</td>
              <td>{j.resource_class}</td>
              <td>
                <StateBadge state={j.state} />
              </td>
              <td>
                {j.progress_current}/{j.progress_total}
              </td>
              <td>{new Date(j.created_at + 'Z').toLocaleString()}</td>
            </tr>
          ))}
          {jobs.length === 0 && (
            <tr>
              <td colSpan={6} style={{ opacity: 0.6 }}>
                No jobs yet.
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  )
}
