import { useState } from 'react'
import { api, type ConfigRevisionOut } from '../api'
import { usePolling } from '../hooks/usePolling'

export default function ConfigsPage() {
  const [configs, setConfigs] = useState<ConfigRevisionOut[]>([])
  const [name, setName] = useState('base')
  const [yamlText, setYamlText] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  usePolling(() => {
    api.listConfigs().then(setConfigs).catch((e) => setError(String(e)))
  }, 4000)

  async function onSaveDraft() {
    setBusy(true)
    setError(null)
    try {
      await api.createDraft(name, yamlText)
      setConfigs(await api.listConfigs())
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }

  async function onCommit(id: string) {
    setError(null)
    try {
      await api.commitConfig(id)
      setConfigs(await api.listConfigs())
    } catch (e) {
      setError(String(e))
    }
  }

  const grouped = configs.reduce<Record<string, ConfigRevisionOut[]>>((acc, c) => {
    ;(acc[c.name] ??= []).push(c)
    return acc
  }, {})

  return (
    <div>
      <h2>Configs</h2>
      <p style={{ fontSize: 13, opacity: 0.7 }}>
        Committed revisions are immutable (FR-C). Editing a committed config creates a new
        revision rather than mutating it.
      </p>

      <div className="card">
        <h3>New draft / update draft</h3>
        <div className="form-row">
          <label>
            name:{' '}
            <input value={name} onChange={(e) => setName(e.target.value)} />
          </label>
        </div>
        <textarea
          value={yamlText}
          onChange={(e) => setYamlText(e.target.value)}
          placeholder="Paste config YAML here (e.g. contents of config/base.yaml)"
          rows={10}
          style={{ width: '100%', fontFamily: 'monospace', fontSize: 12 }}
        />
        <div className="form-row">
          <button className="primary" disabled={busy || !yamlText} onClick={onSaveDraft}>
            Save draft
          </button>
        </div>
        {error && <p style={{ color: 'crimson' }}>{error}</p>}
      </div>

      {Object.entries(grouped).map(([cfgName, revisions]) => (
        <div className="card" key={cfgName}>
          <h3>{cfgName}</h3>
          <table className="data-table">
            <thead>
              <tr><th>Rev</th><th>Status</th><th>Hash</th><th>Created</th><th></th></tr>
            </thead>
            <tbody>
              {revisions
                .sort((a, b) => a.revision - b.revision)
                .map((r) => (
                  <tr key={r.id}>
                    <td>{r.revision}</td>
                    <td>
                      <span className={`badge badge-${r.status === 'committed' ? 'succeeded' : 'queued'}`}>
                        {r.status}
                      </span>
                    </td>
                    <td style={{ fontFamily: 'monospace', fontSize: 12 }}>{r.content_hash.slice(0, 12)}</td>
                    <td>{new Date(r.created_at + 'Z').toLocaleString()}</td>
                    <td>
                      {r.status === 'draft' && (
                        <button onClick={() => onCommit(r.id)}>Commit</button>
                      )}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      ))}
    </div>
  )
}
