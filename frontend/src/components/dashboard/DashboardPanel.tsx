import { useEffect, useState } from 'react'

import { HealthResponse, getHealth } from '../../services/api'

interface DashboardPanelProps {
  user: {
    institution: string
    role: string
  }
}

export function DashboardPanel({ user }: DashboardPanelProps) {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [errorMessage, setErrorMessage] = useState('')
  const [isLoading, setIsLoading] = useState(true)

  useEffect(() => {
    let isMounted = true

    async function loadHealth() {
      try {
        const snapshot = await getHealth()
        if (isMounted) {
          setHealth(snapshot)
          setErrorMessage('')
        }
      } catch (error) {
        if (isMounted) {
          setErrorMessage(error instanceof Error ? error.message : 'Failed to load system health.')
        }
      } finally {
        if (isMounted) {
          setIsLoading(false)
        }
      }
    }

    loadHealth()
    const intervalId = window.setInterval(loadHealth, 12000)

    return () => {
      isMounted = false
      window.clearInterval(intervalId)
    }
  }, [])

  const metrics = [
    {
      label: 'Total chunks',
      value: isLoading ? '...' : String(health?.total_chunks ?? 0),
      detail: 'stored across the vector database',
    },
    {
      label: 'Requirement chunks',
      value: isLoading ? '...' : String(health?.naac_chunks ?? 0),
      detail: 'NAAC requirement context available',
    },
    {
      label: 'Evidence chunks',
      value: isLoading ? '...' : String(health?.mvsr_chunks ?? 0),
      detail: 'institutional evidence currently indexed',
    },
  ]

  return (
    <section className="view-stack">
      <article className="view-hero glass-panel lift-fade">
        <div>
          <p className="eyebrow">Dashboard</p>
          <h2>{user.institution}</h2>
          <p>
            The live operations surface for backend health, vector-store readiness,
            and end-to-end compliance system posture.
          </p>
        </div>
        <div className="hero-chip">Role: {user.role}</div>
      </article>

      <section className="metric-grid">
        {metrics.map((item, index) => (
          <article
            className="glass-panel stat-card lift-fade"
            key={item.label}
            style={{ animationDelay: `${0.08 * (index + 1)}s` }}
          >
            <span className="stat-value">{item.value}</span>
            <h3>{item.label}</h3>
            <p>{item.detail}</p>
          </article>
        ))}
      </section>

      <section className="two-column-grid">
        <article className="glass-panel content-card">
          <p className="eyebrow">System Health</p>
          <h3>Backend readiness</h3>
          {health ? (
            <div className="timeline-list">
              <div>
                <strong>Status</strong>
                <p>{health.status}</p>
              </div>
              <div>
                <strong>Database reachability</strong>
                <p>{health.database_message}</p>
              </div>
              <div>
                <strong>Agent 1 readiness</strong>
                <p>{health.ingestion_pipeline_ready ? 'Ready' : 'Blocked by configuration or database.'}</p>
              </div>
              <div>
                <strong>Agent 2 and 3 readiness</strong>
                <p>{health.query_pipeline_ready ? 'Ready' : 'Blocked by configuration or database.'}</p>
              </div>
            </div>
          ) : (
            <p className="empty-state-copy">
              {errorMessage || 'Health metrics are loading from GET /api/health.'}
            </p>
          )}
        </article>

        <article className="glass-panel content-card">
          <p className="eyebrow">Model Inventory</p>
          <h3>Current runtime configuration</h3>
          {health ? (
            <div className="timeline-list">
              <div>
                <strong>LLM model</strong>
                <p>{health.llm_model}</p>
              </div>
              <div>
                <strong>Embedding model</strong>
                <p>{health.embedding_model}</p>
              </div>
              <div>
                <strong>Last heartbeat</strong>
                <p>{new Date(health.timestamp).toLocaleString()}</p>
              </div>
            </div>
          ) : (
            <p className="empty-state-copy">
              {errorMessage || 'Model and heartbeat details will appear here.'}
            </p>
          )}
        </article>
      </section>

      {errorMessage ? (
        <article className="glass-panel content-card">
          <p className="eyebrow">Attention</p>
          <h3>Dashboard could not refresh cleanly</h3>
          <p className="form-error">{errorMessage}</p>
        </article>
      ) : null}
    </section>
  )
}
