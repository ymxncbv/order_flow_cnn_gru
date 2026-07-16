import { useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type JobOut, type PaperTradingStateOut, type ReconciliationReportOut } from '../api'
import { usePolling } from '../hooks/usePolling'
import EquityCurveChart from '../components/EquityCurveChart'

function fmt(x: number | null | undefined, digits = 2): string {
  return x === null || x === undefined || !Number.isFinite(x) ? 'n/a' : x.toFixed(digits)
}

function equityFromTrades(netBpsSeries: number[]): number[] {
  let cum = 0
  return netBpsSeries.map((bps) => {
    cum += bps / 10000
    return Math.exp(cum)
  })
}

function DriftSnapshotView({ snapshot }: { snapshot: PaperTradingStateOut['drift_snapshot'] }) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, fontSize: 12 }}>
      <div>
        <h4 style={{ marginBottom: 4 }}>Data monitoring (34.1)</h4>
        <table className="data-table">
          <tbody>
            {Object.entries(snapshot.data).map(([k, v]) => (
              <tr key={k}><td>{k}</td><td>{typeof v === 'number' ? fmt(v, 4) : String(v)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <div>
        <h4 style={{ marginBottom: 4 }}>Prediction monitoring (34.4)</h4>
        <table className="data-table">
          <tbody>
            {Object.entries(snapshot.predictions).map(([k, v]) => (
              <tr key={k}><td>{k}</td><td>{typeof v === 'number' ? fmt(v, 4) : String(v)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <div>
        <h4 style={{ marginBottom: 4 }}>Grid-drift monitoring (34.3)</h4>
        <table className="data-table">
          <tbody>
            {Object.entries(snapshot.grid_drift).map(([k, v]) => (
              <tr key={k}><td>{k}</td><td>{typeof v === 'number' ? fmt(v, 4) : String(v)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <div>
        <h4 style={{ marginBottom: 4 }}>Feature monitoring vs. training distribution (34.2)</h4>
        <table className="data-table">
          <thead><tr><th>Feature</th><th>Live mean</th><th>Training center</th><th>Clip rate</th></tr></thead>
          <tbody>
            {Object.entries(snapshot.features).map(([name, f]) => (
              <tr key={name}>
                <td style={{ fontFamily: 'monospace' }}>{name}</td>
                <td>{fmt(f.live_mean, 3)}</td>
                <td>{fmt(f.training_center, 3)}</td>
                <td>{fmt(f.clip_hit_rate, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function ReconciliationView({ jobId }: { jobId: string }) {
  const [date, setDate] = useState(new Date().toISOString().slice(0, 10))
  const [report, setReport] = useState<ReconciliationReportOut | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function onLoad() {
    setError(null)
    try {
      setReport(await api.getPaperTradingReconciliation(jobId, date))
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div className="card">
      <h3>Daily reconciliation (34.5)</h3>
      <div className="form-row">
        <label>date: <input type="date" value={date} onChange={(e) => setDate(e.target.value)} /></label>
        <button className="primary" onClick={onLoad}>Load</button>
      </div>
      {error && <p style={{ color: 'crimson' }}>{error}</p>}
      {report && (
        <div>
          <table className="data-table" style={{ marginTop: 8 }}>
            <tbody>
              <tr><td>Trades</td><td>{report.n_trades}</td><td>Total net return</td><td>{fmt(report.economic_metrics.total_net_return_bps, 0)}bps</td></tr>
              <tr><td>Win rate</td><td>{fmt(report.economic_metrics.win_rate * 100, 0)}%</td><td>Market exposure</td><td>{fmt(report.economic_metrics.market_exposure * 100, 0)}%</td></tr>
              <tr><td>Entry slippage (mean)</td><td>{fmt(report.entry_slippage_bps_mean, 2)}bps</td><td>Exit slippage (mean)</td><td>{fmt(report.exit_slippage_bps_mean, 2)}bps</td></tr>
              <tr><td>Funding cost (mean)</td><td>{fmt(report.funding_cost_bps_mean, 2)}bps</td><td>Funding observed fraction</td><td>{fmt(report.funding_observed_fraction, 2)}</td></tr>
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

function LiveDashboard({ jobId }: { jobId: string }) {
  const [job, setJob] = useState<JobOut | null>(null)
  const [state, setState] = useState<PaperTradingStateOut | null>(null)
  const [error, setError] = useState<string | null>(null)

  // Ungated, ~2s polling - a live collector is never terminal, matching TrainingPage's own
  // "poll forever, no terminal-state gate" pattern for long-running progress.
  usePolling(() => {
    api.getJob(jobId).then(setJob).catch((e) => setError(String(e)))
    api.getPaperTradingState(jobId).then(setState).catch((e) => setError(String(e)))
  }, 2000)

  async function onCancel() {
    try {
      await api.cancelJob(jobId)
      setJob(await api.getJob(jobId))
    } catch (e) {
      setError(String(e))
    }
  }

  if (error) return <p style={{ color: 'crimson' }}>{error}</p>
  if (!job || !state) return <p>Loading...</p>

  const netBpsSeries = state.recent_trades.map((t) => t.net_bps)
  const equity = equityFromTrades(netBpsSeries)

  return (
    <div>
      <div className="card">
        <h3>
          Job {jobId.slice(0, 8)} <span className={`badge badge-${job.state.toLowerCase()}`}>{job.state}</span>
        </h3>
        <p style={{ fontSize: 12, opacity: 0.75 }}>
          symbol={state.symbol} &nbsp;|&nbsp; study_generation_id={state.study_generation_id}
          &nbsp;|&nbsp; last_processed_agg_trade_id={state.last_processed_agg_trade_id}
          &nbsp;|&nbsp; next_expected_candle={new Date(state.next_expected_candle_start_ms).toISOString()}
          &nbsp;|&nbsp; updated {new Date(state.updated_at + 'Z').toLocaleTimeString()}
        </p>
        {(job.state === 'QUEUED' || job.state === 'RUNNING') && (
          <button className="danger" onClick={onCancel}>Stop collector</button>
        )}
        {job.error_message && <p style={{ color: 'crimson' }}>{job.error_message}</p>}
      </div>

      <div className="card">
        <h3>Open position</h3>
        {state.open_position ? (
          <table className="data-table">
            <tbody>
              <tr><td>Direction</td><td>{state.open_position.direction}</td></tr>
              <tr><td>Decision time</td><td>{new Date(state.open_position.decision_time_ms).toISOString()}</td></tr>
              <tr><td>sigma_label</td><td>{fmt(state.open_position.sigma_label, 5)}</td></tr>
            </tbody>
          </table>
        ) : <p style={{ opacity: 0.6 }}>No open position.</p>}

        {state.last_decision && (
          <>
            <h4 style={{ marginTop: 12, marginBottom: 4 }}>Last EV decision</h4>
            <table className="data-table">
              <tbody>
                <tr><td>Direction</td><td>{state.last_decision.direction}</td></tr>
                <tr><td>EV long / short (bps)</td><td>{fmt(state.last_decision.ev_long_bps)} / {fmt(state.last_decision.ev_short_bps)}</td></tr>
                <tr><td>p_up / p_down / p_neutral</td>
                    <td>{fmt(state.last_decision.p_up)} / {fmt(state.last_decision.p_down)} / {fmt(state.last_decision.p_neutral)}</td></tr>
                <tr><td>barrier_bps</td><td>{fmt(state.last_decision.barrier_bps)}</td></tr>
              </tbody>
            </table>
          </>
        )}
      </div>

      <div className="card">
        <h3>Recent trades ({state.recent_trades.length})</h3>
        {equity.length > 1 && <EquityCurveChart equity={equity} drawdownBps={equity.map(() => 0)} />}
        <table className="data-table" style={{ fontSize: 12, marginTop: 8 }}>
          <thead><tr><th>Entry</th><th>Direction</th><th>Net bps</th><th>Funding provenance</th></tr></thead>
          <tbody>
            {state.recent_trades.slice(-50).reverse().map((t, i) => (
              <tr key={i}>
                <td>{new Date(t.entry_time_ms).toISOString()}</td>
                <td>{t.direction}</td>
                <td>{fmt(t.net_bps, 1)}</td>
                <td>{t.funding_provenance}</td>
              </tr>
            ))}
            {state.recent_trades.length === 0 && <tr><td colSpan={4} style={{ opacity: 0.6 }}>No trades resolved yet.</td></tr>}
          </tbody>
        </table>
      </div>

      <div className="card">
        <h3>Drift monitoring (systemplan.txt 34)</h3>
        <DriftSnapshotView snapshot={state.drift_snapshot} />
      </div>

      <ReconciliationView jobId={jobId} />
    </div>
  )
}

export default function LiveTradingPage() {
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [studyGenerationId, setStudyGenerationId] = useState('')
  const [jobId, setJobId] = useState<string | null>(null)
  const [liveJobs, setLiveJobs] = useState<JobOut[]>([])
  const [error, setError] = useState<string | null>(null)

  usePolling(() => {
    api.listJobs().then((jobs) => setLiveJobs(jobs.filter((j) => j.job_type === 'run_paper_trading')))
      .catch((e) => setError(String(e)))
  }, 5000)

  async function onStart() {
    setError(null)
    try {
      const job = await api.submitPaperTradingRun(symbol, studyGenerationId)
      setJobId(job.id)
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div>
      <h2>Paper Trading (Phase 9)</h2>
      <p style={{ fontSize: 13, opacity: 0.7 }}>
        Requires a frozen Milestone 8 study generation - checkpoint, temperature, EV policy,
        cost/latency assumptions, feature/label versions, and sequence length are all loaded
        verbatim from it via <Link to="/final-test">Final Test</Link>. There is no way to pick a
        checkpoint directly here: that would let paper trading silently evaluate a configuration
        other than the one actually frozen for deployment.
      </p>

      <div className="card">
        <h3>Start collector</h3>
        <div className="form-row">
          <label>symbol: <input value={symbol} onChange={(e) => setSymbol(e.target.value)} style={{ width: 100 }} /></label>
          <label>study_generation_id: <input value={studyGenerationId}
            onChange={(e) => setStudyGenerationId(e.target.value)} style={{ width: 280 }} /></label>
          <button className="primary" disabled={!studyGenerationId} onClick={onStart}>Start paper trading</button>
        </div>
        {error && <p style={{ color: 'crimson' }}>{error}</p>}

        <h4 style={{ marginTop: 12, marginBottom: 4 }}>Known paper-trading jobs</h4>
        <table className="data-table" style={{ fontSize: 12 }}>
          <thead><tr><th>Job</th><th>State</th><th>Created</th><th></th></tr></thead>
          <tbody>
            {liveJobs.map((j) => (
              <tr key={j.id}>
                <td style={{ fontFamily: 'monospace' }}>{j.id.slice(0, 8)}</td>
                <td><span className={`badge badge-${j.state.toLowerCase()}`}>{j.state}</span></td>
                <td>{new Date(j.created_at + 'Z').toLocaleString()}</td>
                <td><button onClick={() => setJobId(j.id)}>View</button> <Link to={`/jobs/${j.id}`}>log</Link></td>
              </tr>
            ))}
            {liveJobs.length === 0 && <tr><td colSpan={4} style={{ opacity: 0.6 }}>No paper-trading jobs yet.</td></tr>}
          </tbody>
        </table>
      </div>

      {jobId && <LiveDashboard jobId={jobId} />}
    </div>
  )
}
