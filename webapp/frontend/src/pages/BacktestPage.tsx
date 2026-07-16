import { useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type BacktestReportOut, type CostScenarioReport, type LatencyScenarioReport } from '../api'
import { usePolling } from '../hooks/usePolling'
import EquityCurveChart from '../components/EquityCurveChart'

function fmt(x: number | null | undefined, digits = 2): string {
  return x === null || x === undefined || !Number.isFinite(x) ? 'n/a' : x.toFixed(digits)
}

const COST_SCENARIOS = ['low', 'base', 'stress']

function MatrixOverview({ report, onSelect, selected }: {
  report: BacktestReportOut
  onSelect: (cost: string, latency: string) => void
  selected: { cost: string; latency: string }
}) {
  return (
    <table className="data-table">
      <thead>
        <tr>
          <th>Cost scenario</th>
          {report.latency_scenarios_ms.map((l) => <th key={l}>{l}ms</th>)}
        </tr>
      </thead>
      <tbody>
        {COST_SCENARIOS.filter((c) => report.scenarios[c]).map((cost) => (
          <tr key={cost}>
            <td>{cost} <span style={{ fontSize: 10, opacity: 0.6 }}>({report.scenarios[cost].cost_provenance})</span></td>
            {report.latency_scenarios_ms.map((l) => {
              const scen = report.scenarios[cost].latency_scenarios[String(l)]
              const isSelected = selected.cost === cost && selected.latency === String(l)
              const netReturn = scen?.economic_metrics.total_net_return_bps ?? 0
              return (
                <td key={l}>
                  <button
                    onClick={() => onSelect(cost, String(l))}
                    style={{
                      background: isSelected ? '#2a78d6' : 'transparent',
                      color: isSelected ? '#fff' : netReturn >= 0 ? '#1baf7a' : '#c73534',
                      border: '1px solid var(--border)', borderRadius: 4, padding: '2px 6px',
                      cursor: 'pointer', fontSize: 12,
                    }}
                  >
                    {fmt(netReturn, 0)}bps ({scen?.n_trades ?? 0})
                  </button>
                </td>
              )
            })}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function StabilityBreakdown({ breakdown }: { breakdown: Record<string, Record<string, { n_trades: number; total_net_return_bps: number; win_rate: number }>> }) {
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16 }}>
      {Object.entries(breakdown).map(([axis, groups]) => (
        <div key={axis}>
          <div style={{ fontSize: 12, fontWeight: 600 }}>{axis}</div>
          <table className="data-table" style={{ fontSize: 11 }}>
            <thead><tr><th>Group</th><th>n</th><th>Net bps</th><th>Win rate</th></tr></thead>
            <tbody>
              {Object.entries(groups).map(([g, m]) => (
                <tr key={g}>
                  <td>{g}</td><td>{m.n_trades}</td><td>{fmt(m.total_net_return_bps, 0)}</td>
                  <td>{fmt(m.win_rate * 100, 0)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </div>
  )
}

function ScenarioDetail({ costReport, scenario }: { costReport: CostScenarioReport; scenario: LatencyScenarioReport }) {
  const m = scenario.economic_metrics
  return (
    <div>
      <div style={{ display: 'flex', gap: 8, marginBottom: 8, flexWrap: 'wrap' }}>
        {Object.entries(scenario.cost_provenance).map(([k, v]) => (
          <span key={k} className="badge" style={{
            background: v === 'historically_observed' ? '#1baf7a22' : '#eda10022',
            border: '1px solid var(--border)', fontSize: 11,
          }}>
            {k}: {v.replace(/_/g, ' ')}
          </span>
        ))}
      </div>

      <EquityCurveChart equity={scenario.equity_curve} drawdownBps={scenario.drawdown_curve_bps} />

      <table className="data-table" style={{ marginTop: 8 }}>
        <tbody>
          <tr><td>Total net return</td><td>{fmt(m.total_net_return_bps, 0)}bps</td>
              <td>Annualized</td><td>{m.annualized_return_pct === null ? 'n/a' : `${fmt(m.annualized_return_pct)}%`}</td></tr>
          <tr><td>Max drawdown</td><td>{fmt(m.max_drawdown_bps, 0)}bps</td>
              <td>Return/MaxDD</td><td>{fmt(m.return_over_max_drawdown)}</td></tr>
          <tr><td>Sharpe</td><td>{fmt(m.sharpe_ratio)}</td>
              <td>Sortino</td><td>{fmt(m.sortino_ratio)}</td></tr>
          <tr><td>Profit factor</td><td>{fmt(m.profit_factor)}</td>
              <td>Win rate</td><td>{fmt(m.win_rate * 100, 0)}%</td></tr>
          <tr><td>Avg/median bps</td><td>{fmt(m.average_net_bps_per_trade, 0)} / {fmt(m.median_net_bps_per_trade, 0)}</td>
              <td>Trades (long/short)</td><td>{m.long_trade_count}/{m.short_trade_count}</td></tr>
          <tr><td>Turnover/day</td><td>{fmt(m.turnover_per_day)}</td>
              <td>Market exposure</td><td>{fmt(m.market_exposure * 100, 0)}%</td></tr>
          <tr><td>Best / worst trade</td><td>{fmt(m.best_trade_bps, 0)} / {fmt(m.worst_trade_bps, 0)}bps</td>
              <td>Consec. wins/losses</td><td>{m.consecutive_wins}/{m.consecutive_losses}</td></tr>
        </tbody>
      </table>

      <h4 style={{ marginTop: 12, marginBottom: 4 }}>Block-bootstrap 95% CIs</h4>
      <table className="data-table" style={{ fontSize: 12 }}>
        <thead><tr><th>Metric</th><th>Point</th><th>CI low</th><th>CI high</th></tr></thead>
        <tbody>
          {Object.entries(scenario.bootstrap_cis).map(([name, ci]) => (
            <tr key={name}>
              <td>{name}</td><td>{fmt(ci.point_estimate)}</td><td>{fmt(ci.ci_low)}</td><td>{fmt(ci.ci_high)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      {Object.keys(scenario.stability_breakdowns).length > 0 && (
        <>
          <h4 style={{ marginTop: 12, marginBottom: 4 }}>Stability breakdowns (27.3)</h4>
          <StabilityBreakdown breakdown={scenario.stability_breakdowns as never} />
        </>
      )}

      <details style={{ marginTop: 12 }}>
        <summary style={{ cursor: 'pointer', fontSize: 12 }}>trade ledger ({scenario.trade_ledger.length} trades)</summary>
        <table className="data-table" style={{ fontSize: 11 }}>
          <thead><tr><th>Entry</th><th>Direction</th><th>Net bps</th><th>Holding (min)</th><th>Funding</th></tr></thead>
          <tbody>
            {scenario.trade_ledger.slice(0, 50).map((t, i) => (
              <tr key={i}>
                <td>{new Date(t.entry_time_ms).toISOString()}</td>
                <td>{t.direction}</td>
                <td>{fmt(t.net_bps, 1)}</td>
                <td>{fmt(t.holding_time_ms / 60000, 1)}</td>
                <td>{t.funding_provenance}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  )
}

function ReportCard({ report }: { report: BacktestReportOut }) {
  const [selected, setSelected] = useState({ cost: 'base', latency: String(report.latency_scenarios_ms[0]) })
  const costReport = report.scenarios[selected.cost]
  const scenario = costReport?.latency_scenarios[selected.latency]

  return (
    <div className="card">
      <h3>Backtest {report.artifact_id}</h3>
      <p style={{ fontSize: 13, opacity: 0.75 }}>
        cnn_gru_artifact={report.cnn_gru_artifact_id} &nbsp;|&nbsp; variant={report.variant} seed={report.seed}
        &nbsp;|&nbsp; temperature={fmt(report.temperature, 3)}
        &nbsp;|&nbsp; funding data available:{' '}
        <span className={report.funding_data_available ? 'badge badge-succeeded' : 'badge badge-stale'}>
          {report.funding_data_available ? 'yes' : 'no (conservative allowance)'}
        </span>
      </p>
      <p style={{ fontSize: 13 }}>Total net return (bps) by scenario &mdash; click a cell to inspect:</p>
      <MatrixOverview report={report} selected={selected} onSelect={(cost, latency) => setSelected({ cost, latency })} />
      {costReport && scenario && (
        <div style={{ marginTop: 16 }}>
          <h4>{selected.cost} cost &times; {selected.latency}ms latency</h4>
          <ScenarioDetail costReport={costReport} scenario={scenario} />
        </div>
      )}
    </div>
  )
}

export default function BacktestPage() {
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [cnnGruArtifactId, setCnnGruArtifactId] = useState('')
  const [variant, setVariant] = useState('unweighted')
  const [seed, setSeed] = useState('11')
  const [configRevisionId, setConfigRevisionId] = useState('')
  const [reports, setReports] = useState<BacktestReportOut[]>([])
  const [submittedJobIds, setSubmittedJobIds] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)

  usePolling(() => {
    api.listBacktestReports(symbol).then(setReports).catch((e) => setError(String(e)))
  }, 10000)

  async function onSubmit() {
    setError(null)
    try {
      const job = await api.submitBacktestRun(symbol, cnnGruArtifactId, variant, Number(seed),
                                               configRevisionId || undefined)
      setSubmittedJobIds((prev) => [job.id, ...prev])
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div>
      <h2>Backtest (ExecutionSimulator)</h2>
      <p style={{ fontSize: 13, opacity: 0.7 }}>
        Fits the EV policy (25) on inner_calibration only (FR-D), then runs the
        ExecutionSimulator on outer_evaluation across every cost scenario (24.7: low/base/
        stress) &times; latency scenario (17.2: 100/250/500/1000ms) combination. Every report
        tags each cost component as historically-observed, configured-assumption, or
        configured-conservative-allowance (FR-F) - never silently blended.
      </p>

      <div className="card">
        <h3>Run</h3>
        <div className="form-row">
          <label>symbol: <input value={symbol} onChange={(e) => setSymbol(e.target.value)} style={{ width: 100 }} /></label>
          <label>cnn_gru_artifact_id: <input value={cnnGruArtifactId}
            onChange={(e) => setCnnGruArtifactId(e.target.value)} style={{ width: 160 }} /></label>
          <label>variant:{' '}
            <select value={variant} onChange={(e) => setVariant(e.target.value)}>
              <option value="unweighted">unweighted</option>
              <option value="weighted">weighted</option>
            </select>
          </label>
          <label>seed: <input value={seed} onChange={(e) => setSeed(e.target.value)} style={{ width: 60 }} /></label>
        </div>
        <div className="form-row">
          <label>config_revision_id: <input value={configRevisionId}
            onChange={(e) => setConfigRevisionId(e.target.value)} style={{ width: 280 }}
            placeholder="defaults to config/base.yaml" /></label>
          <button className="primary" disabled={!cnnGruArtifactId} onClick={onSubmit}>Run backtest</button>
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

      {reports.map((r) => <ReportCard key={r.artifact_id} report={r} />)}
      {reports.length === 0 && <p style={{ opacity: 0.6 }}>No backtests yet.</p>}
    </div>
  )
}
