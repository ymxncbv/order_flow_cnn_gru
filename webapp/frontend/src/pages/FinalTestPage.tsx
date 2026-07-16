import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  api,
  type AcceptanceChecklistItemOut,
  type FinalFoldReportOut,
  type FinalTestReportOut,
  type StudyGenerationDetailOut,
  type StudyGenerationOut,
} from '../api'
import { usePolling } from '../hooks/usePolling'
import EquityCurveChart from '../components/EquityCurveChart'

function fmt(x: number | null | undefined, digits = 2): string {
  return x === null || x === undefined || !Number.isFinite(x) ? 'n/a' : x.toFixed(digits)
}

function fmtDate(ms: number): string {
  return new Date(ms).toISOString().slice(0, 10)
}

const STATUS_COLOR: Record<string, string> = { pass: '#1baf7a', fail: '#c73534', warn: '#eda100', not_yet_applicable: '#888' }

function ChecklistView({ items }: { items: AcceptanceChecklistItemOut[] }) {
  return (
    <table className="data-table" style={{ fontSize: 12 }}>
      <thead><tr><th>Criterion</th><th>Description</th><th>Status</th><th>Detail</th></tr></thead>
      <tbody>
        {items.map((it) => (
          <tr key={it.criterion}>
            <td style={{ fontFamily: 'monospace' }}>{it.criterion}</td>
            <td>{it.description}</td>
            <td><span className="badge" style={{ background: `${STATUS_COLOR[it.status]}22`, border: `1px solid ${STATUS_COLOR[it.status]}` }}>{it.status}</span></td>
            <td style={{ opacity: 0.8 }}>{it.detail}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function FinalTestReportView({ report }: { report: FinalTestReportOut }) {
  const m = report.economic_metrics
  return (
    <div>
      <div style={{ display: 'flex', gap: 8, marginBottom: 8, flexWrap: 'wrap' }}>
        {Object.entries(report.cost_provenance).map(([k, v]) => (
          <span key={k} className="badge" style={{ background: v === 'historically_observed' ? '#1baf7a22' : '#eda10022', border: '1px solid var(--border)', fontSize: 11 }}>
            {k}: {v.replace(/_/g, ' ')}
          </span>
        ))}
      </div>
      <EquityCurveChart equity={report.equity_curve} drawdownBps={report.drawdown_curve_bps} />
      <table className="data-table" style={{ marginTop: 8 }}>
        <tbody>
          <tr><td>Trades</td><td>{report.n_trades}</td><td>Total net return</td><td>{fmt(m.total_net_return_bps, 0)}bps</td></tr>
          <tr><td>Max drawdown</td><td>{fmt(m.max_drawdown_bps, 0)}bps</td><td>Sharpe</td><td>{fmt(m.sharpe_ratio)}</td></tr>
          <tr><td>Win rate</td><td>{fmt(m.win_rate * 100, 0)}%</td><td>Market exposure</td><td>{fmt(m.market_exposure * 100, 0)}%</td></tr>
        </tbody>
      </table>
      <p style={{ fontSize: 11, opacity: 0.7, marginTop: 8 }}>
        request_hash={report.request_hash} &nbsp;prediction_file_hash={report.prediction_file_hash}
        &nbsp;trade_ledger_hash={report.trade_ledger_hash} &nbsp;report_hash={report.report_hash}
      </p>
      <details style={{ marginTop: 8 }}>
        <summary style={{ cursor: 'pointer', fontSize: 12 }}>trade ledger ({report.trade_ledger.length} trades)</summary>
        <table className="data-table" style={{ fontSize: 11 }}>
          <thead><tr><th>Entry</th><th>Direction</th><th>Net bps</th></tr></thead>
          <tbody>
            {report.trade_ledger.slice(0, 100).map((t, i) => (
              <tr key={i}><td>{new Date(t.entry_time_ms).toISOString()}</td><td>{t.direction}</td><td>{fmt(t.net_bps, 1)}</td></tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  )
}

const OUTCOME_COLOR: Record<string, string> = {
  SUCCESS: '#1baf7a', OPERATIONAL_FAILURE: '#eda100', FAILURE_WITH_USABLE_RESULT: '#c73534',
}

function AttemptHistory({ attempts }: { attempts: StudyGenerationOut['attempts'] }) {
  if (attempts.length === 0) {
    return <p style={{ fontSize: 12, opacity: 0.6 }}>No final-test attempts yet.</p>
  }
  return (
    <table className="data-table" style={{ fontSize: 12 }}>
      <thead><tr><th>Attempt</th><th>Outcome</th><th>Usable result</th><th>Recorded</th><th>Failure reason</th></tr></thead>
      <tbody>
        {attempts.map((a) => (
          <tr key={a.attempt}>
            <td>{a.attempt}</td>
            <td><span className="badge" style={{ background: `${OUTCOME_COLOR[a.outcome]}22`, border: `1px solid ${OUTCOME_COLOR[a.outcome]}` }}>{a.outcome}</span></td>
            <td>{String(a.usable_result)}</td>
            <td>{a.recorded_at}</td>
            <td style={{ opacity: 0.8 }}>{a.failure_reason ?? '-'}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function StudyGenerationCard({ symbol, summary, finalTestReports, onChanged }: {
  symbol: string
  summary: StudyGenerationOut
  finalTestReports: FinalTestReportOut[]
  onChanged: () => void
}) {
  const [detail, setDetail] = useState<StudyGenerationDetailOut | null>(null)
  const [error, setError] = useState<string | null>(null)
  const report = finalTestReports.find((r) => r.study_generation_id === summary.study_generation_id)

  async function loadDetail() {
    try {
      setDetail(await api.getStudyGenerationDetail(summary.study_generation_id))
    } catch (e) {
      setError(String(e))
    }
  }

  async function onRunFinalTest() {
    setError(null)
    try {
      await api.submitFinalTestRun(symbol, summary.study_generation_id)
      onChanged()
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div className="card">
      <h3>
        Study generation {summary.study_generation_id}{' '}
        <span className={summary.rerun_eligible ? 'badge' : 'badge badge-succeeded'}>{summary.status}</span>
      </h3>
      <p style={{ fontSize: 12, opacity: 0.75 }}>
        frozen {summary.frozen_at_utc} &nbsp;|&nbsp; git {summary.git_commit?.slice(0, 8) ?? 'n/a'}
        &nbsp;|&nbsp; cnn_gru={String(summary.frozen_decisions.cnn_gru_artifact_id)}{' '}
        variant={String(summary.frozen_decisions.variant)} seed={String(summary.frozen_decisions.seed)}
        &nbsp;|&nbsp; cost={String(summary.frozen_decisions.cost_scenario)} latency={String(summary.frozen_decisions.latency_scenario_ms)}ms
        &nbsp;|&nbsp; holdout {fmtDate(Number(summary.frozen_decisions.holdout_start_ms))} &rarr; {fmtDate(Number(summary.frozen_decisions.holdout_end_ms))}
      </p>

      {!summary.rerun_eligible && (
        <p style={{ fontSize: 12, background: '#c7353422', border: '1px solid #c73534', padding: 6, borderRadius: 4 }}>
          PERMANENTLY CLOSED - the most recent attempt was a {summary.attempts.at(-1)?.outcome} (a
          success, or a failure that already exposed a usable result, both close a study
          generation forever). A scientific or configuration change requires a NEW study
          generation and a new unseen evaluation period - this one can never be rerun.
        </p>
      )}
      {summary.rerun_eligible && summary.attempts.length > 0 && (
        <p style={{ fontSize: 12, background: '#eda10022', border: '1px solid #eda100', padding: 6, borderRadius: 4 }}>
          The most recent attempt was a genuine operational failure that exposed no usable
          result - eligible for one more attempt.
        </p>
      )}

      <div className="form-row">
        <button className="primary" disabled={!summary.rerun_eligible} onClick={onRunFinalTest}>
          {summary.attempts.length === 0 ? 'Run final test' : 'Retry final test (after operational failure)'}
        </button>
        <button onClick={loadDetail}>Load checklist / frozen decisions</button>
      </div>
      {error && <p style={{ color: 'crimson' }}>{error}</p>}

      <h4 style={{ marginTop: 12, marginBottom: 4 }}>Attempt history</h4>
      <AttemptHistory attempts={summary.attempts} />

      {detail && (
        <>
          <h4 style={{ marginTop: 12 }}>Acceptance checklist (35/36)</h4>
          <ChecklistView items={detail.acceptance_checklist} />
          <details style={{ marginTop: 8 }}>
            <summary style={{ cursor: 'pointer', fontSize: 12 }}>frozen decisions</summary>
            <pre style={{ fontSize: 11, whiteSpace: 'pre-wrap' }}>{JSON.stringify(detail.frozen_decisions, null, 2)}</pre>
          </details>
        </>
      )}

      {report && (
        <div style={{ marginTop: 12 }}>
          <h4>Final test result</h4>
          <FinalTestReportView report={report} />
        </div>
      )}
    </div>
  )
}

export default function FinalTestPage() {
  const [symbol, setSymbol] = useState('BTCUSDT')
  const [referenceFoldArtifactId, setReferenceFoldArtifactId] = useState('')
  const [labelArtifactId, setLabelArtifactId] = useState('')
  const [finalFoldArtifactId, setFinalFoldArtifactId] = useState('')
  const [featureArtifactId, setFeatureArtifactId] = useState('')
  const [cnnGruArtifactId, setCnnGruArtifactId] = useState('')
  const [variant, setVariant] = useState('unweighted')
  const [seed, setSeed] = useState('11')
  const [costScenario, setCostScenario] = useState('base')
  const [latencyScenarioMs, setLatencyScenarioMs] = useState('250')
  const [configRevisionId, setConfigRevisionId] = useState('')
  const [finalFoldReports, setFinalFoldReports] = useState<FinalFoldReportOut[]>([])
  const [studyGenerations, setStudyGenerations] = useState<StudyGenerationOut[]>([])
  const [finalTestReports, setFinalTestReports] = useState<FinalTestReportOut[]>([])
  const [submittedJobIds, setSubmittedJobIds] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)

  function refresh() {
    api.listFinalFoldReports(symbol).then(setFinalFoldReports).catch((e) => setError(String(e)))
    api.listStudyGenerations(symbol).then(setStudyGenerations).catch((e) => setError(String(e)))
    api.listFinalTestReports(symbol).then(setFinalTestReports).catch((e) => setError(String(e)))
  }

  usePolling(refresh, 10000)

  async function onBuildFinalFold() {
    setError(null)
    try {
      const job = await api.submitFinalFoldBuild(symbol, referenceFoldArtifactId, labelArtifactId,
                                                  configRevisionId || undefined)
      setSubmittedJobIds((prev) => [job.id, ...prev])
    } catch (e) {
      setError(String(e))
    }
  }

  async function onBuildFinalFoldFeatures() {
    setError(null)
    try {
      const job = await api.submitFinalFoldFeaturesBuild(symbol, referenceFoldArtifactId,
                                                           configRevisionId || undefined)
      setSubmittedJobIds((prev) => [job.id, ...prev])
    } catch (e) {
      setError(String(e))
    }
  }

  async function onFreeze() {
    setError(null)
    try {
      await api.freezeStudyGeneration({
        symbol, final_fold_artifact_id: finalFoldArtifactId, feature_artifact_id: featureArtifactId,
        cnn_gru_artifact_id: cnnGruArtifactId, variant, seed: Number(seed),
        cost_scenario: costScenario, latency_scenario_ms: Number(latencyScenarioMs),
        config_revision_id: configRevisionId || undefined,
      })
      refresh()
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div>
      <h2>Frozen Final Test (Phase 8, FR-E)</h2>
      <p style={{ fontSize: 13, opacity: 0.7 }}>
        Builds a "final fold" (maximized pre-holdout fit &rarr; chronological calibration tail
        &rarr; sealed HOLDOUT, no outer_evaluation stage), trains a frozen_candidate checkpoint
        on it (via the existing CNN-GRU training page/job, stage=&quot;frozen_candidate&quot;),
        freezes every decision into an immutable study generation, then runs the final test
        exactly once against HOLDOUT. A study generation can only be re-tested if a recorded
        operational failure justifies it (FR-E) - never for a scientific or strategy change.
      </p>

      <div className="card">
        <h3>1. Build final fold + final-fold features</h3>
        <div className="form-row">
          <label>symbol: <input value={symbol} onChange={(e) => setSymbol(e.target.value)} style={{ width: 100 }} /></label>
          <label>reference_fold_artifact_id: <input value={referenceFoldArtifactId}
            onChange={(e) => setReferenceFoldArtifactId(e.target.value)} style={{ width: 160 }}
            placeholder="an existing Stage 3 dev fold" /></label>
          <label>label_artifact_id: <input value={labelArtifactId}
            onChange={(e) => setLabelArtifactId(e.target.value)} style={{ width: 160 }} /></label>
        </div>
        <div className="form-row">
          <label>config_revision_id: <input value={configRevisionId}
            onChange={(e) => setConfigRevisionId(e.target.value)} style={{ width: 280 }}
            placeholder="defaults to config/base.yaml" /></label>
          <button className="primary" disabled={!referenceFoldArtifactId || !labelArtifactId} onClick={onBuildFinalFold}>Build final fold</button>
          <button className="primary" disabled={!referenceFoldArtifactId} onClick={onBuildFinalFoldFeatures}>Build final-fold features</button>
        </div>
        <p style={{ fontSize: 12, opacity: 0.7 }}>
          Then train the frozen candidate from the <Link to="/training">CNN-GRU training page</Link> using
          the resulting artifact ids above with stage=&quot;frozen_candidate&quot; (single seed, full epoch budget).
        </p>
        {error && <p style={{ color: 'crimson' }}>{error}</p>}
        {submittedJobIds.length > 0 && (
          <p style={{ fontSize: 13 }}>
            Submitted:{' '}
            {submittedJobIds.map((id, i) => (
              <span key={id}>{i > 0 && ', '}<Link to={`/jobs/${id}`}>{id.slice(0, 8)}</Link></span>
            ))}
          </p>
        )}
        <table className="data-table" style={{ marginTop: 8, fontSize: 12 }}>
          <thead><tr><th>artifact_id</th><th>holdout</th><th>fit rows</th><th>calibration_tail rows</th></tr></thead>
          <tbody>
            {finalFoldReports.map((r) => (
              <tr key={r.artifact_id}>
                <td style={{ fontFamily: 'monospace' }}>{r.artifact_id}</td>
                <td>{fmtDate(r.holdout_start_ms)} &rarr; {fmtDate(r.holdout_end_ms)} ({r.holdout.total_rows} rows, sealed)</td>
                <td>{r.segment_counts.fit ?? 0}</td>
                <td>{r.segment_counts.inner_calibration ?? 0}</td>
              </tr>
            ))}
            {finalFoldReports.length === 0 && <tr><td colSpan={4} style={{ opacity: 0.6 }}>No final folds built yet.</td></tr>}
          </tbody>
        </table>
      </div>

      <div className="card">
        <h3>2. Freeze</h3>
        <div className="form-row">
          <label>final_fold_artifact_id: <input value={finalFoldArtifactId}
            onChange={(e) => setFinalFoldArtifactId(e.target.value)} style={{ width: 140 }} /></label>
          <label>feature_artifact_id: <input value={featureArtifactId}
            onChange={(e) => setFeatureArtifactId(e.target.value)} style={{ width: 140 }} /></label>
          <label>cnn_gru_artifact_id: <input value={cnnGruArtifactId}
            onChange={(e) => setCnnGruArtifactId(e.target.value)} style={{ width: 140 }} /></label>
        </div>
        <div className="form-row">
          <label>variant:{' '}
            <select value={variant} onChange={(e) => setVariant(e.target.value)}>
              <option value="unweighted">unweighted</option>
              <option value="weighted">weighted</option>
            </select>
          </label>
          <label>seed: <input value={seed} onChange={(e) => setSeed(e.target.value)} style={{ width: 60 }} /></label>
          <label>cost_scenario:{' '}
            <select value={costScenario} onChange={(e) => setCostScenario(e.target.value)}>
              <option value="low">low</option><option value="base">base</option><option value="stress">stress</option>
            </select>
          </label>
          <label>latency_scenario_ms: <input value={latencyScenarioMs} onChange={(e) => setLatencyScenarioMs(e.target.value)} style={{ width: 80 }} /></label>
          <button className="primary" disabled={!finalFoldArtifactId || !featureArtifactId || !cnnGruArtifactId} onClick={onFreeze}>Freeze</button>
        </div>
        <p style={{ fontSize: 11, opacity: 0.6 }}>
          Freeze is a synchronous, idempotent action (like committing a config) - it pins
          references and fits the EV policy on the calibration_tail once; it does not train or
          simulate anything itself.
        </p>
      </div>

      <h3>Study generations</h3>
      {studyGenerations.map((sg) => (
        <StudyGenerationCard key={sg.study_generation_id} symbol={symbol} summary={sg}
          finalTestReports={finalTestReports} onChanged={refresh} />
      ))}
      {studyGenerations.length === 0 && <p style={{ opacity: 0.6 }}>No study generations frozen yet.</p>}
    </div>
  )
}
