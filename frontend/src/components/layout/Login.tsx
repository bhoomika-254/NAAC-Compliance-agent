import { FormEvent, useState } from 'react'

import { AppShell } from './AppShell'

interface SessionUser {
  institution: string
  role: string
}

const SESSION_KEY = 'naac-phase2-session'

function loadSession(): SessionUser | null {
  if (typeof window === 'undefined') {
    return null
  }

  const rawSession = window.localStorage.getItem(SESSION_KEY)

  if (!rawSession) {
    return null
  }

  try {
    return JSON.parse(rawSession) as SessionUser
  } catch {
    window.localStorage.removeItem(SESSION_KEY)
    return null
  }
}

export function Login() {
  const [session, setSession] = useState<SessionUser | null>(() => loadSession())
  const [institution, setInstitution] = useState('MVSR Engineering College')
  const [role, setRole] = useState('IQAC Coordinator')
  const [errorMessage, setErrorMessage] = useState('')

  const handleLogin = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()

    const trimmedInstitution = institution.trim()
    const trimmedRole = role.trim()

    if (!trimmedInstitution || !trimmedRole) {
      setErrorMessage('Institution and role are both required.')
      return
    }

    const nextSession = {
      institution: trimmedInstitution,
      role: trimmedRole,
    }

    setErrorMessage('')
    window.localStorage.setItem(SESSION_KEY, JSON.stringify(nextSession))
    setSession(nextSession)
  }

  const handleLogout = () => {
    window.localStorage.removeItem(SESSION_KEY)
    setSession(null)
  }

  if (session) {
    return <AppShell user={session} onLogout={handleLogout} />
  }

  return (
    <main className="login-screen">
      <section className="login-hero lift-fade">
        <p className="eyebrow">Automated NAAC Compliance Intelligence System</p>
        <h1>Warm, deliberate workspace for institutional readiness.</h1>
        <p className="login-copy">
          Phase 2 introduces the visual system, login gate, and navigation
          architecture that later phases will wire to ingestion, querying, and
          operational telemetry.
        </p>

        <div className="hero-metrics">
          <article className="glass-panel metric-card pulse-surface">
            <span className="metric-value">4</span>
            <span className="metric-label">core workspaces scaffolded</span>
          </article>
          <article className="glass-panel metric-card">
            <span className="metric-value">384D</span>
            <span className="metric-label">embedding target reserved</span>
          </article>
          <article className="glass-panel metric-card">
            <span className="metric-value">3</span>
            <span className="metric-label">agents mapped into the flow</span>
          </article>
        </div>
      </section>

      <section className="login-card glass-panel lift-fade">
        <div className="login-card-header">
          <p className="eyebrow">Login</p>
          <h2>Enter the compliance console</h2>
          <p>
            This is a local auth wrapper for the UI shell. Real authentication can
            replace it later without disturbing the route structure.
          </p>
        </div>

        <form className="login-form" onSubmit={handleLogin}>
          <label className="field-group" htmlFor="institution">
            <span>Institution</span>
            <input
              id="institution"
              value={institution}
              onChange={(event) => {
                setInstitution(event.target.value)
                if (errorMessage) {
                  setErrorMessage('')
                }
              }}
              placeholder="MVSR Engineering College"
              required
            />
          </label>

          <label className="field-group" htmlFor="role">
            <span>Role</span>
            <input
              id="role"
              value={role}
              onChange={(event) => {
                setRole(event.target.value)
                if (errorMessage) {
                  setErrorMessage('')
                }
              }}
              placeholder="IQAC Coordinator"
              required
            />
          </label>

          {errorMessage ? <p className="form-error">{errorMessage}</p> : null}

          <div className="login-actions">
            <button className="primary-button" type="submit">
              Open workspace
            </button>
            <span className="helper-note">Stored locally for Phase 2 routing.</span>
          </div>
        </form>
      </section>
    </main>
  )
}
