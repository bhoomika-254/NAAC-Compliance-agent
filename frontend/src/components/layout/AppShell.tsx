import { NavLink, Navigate, Route, Routes } from 'react-router-dom'

import { ChatPanel } from '../chat/ChatPanel'
import { DashboardPanel } from '../dashboard/DashboardPanel'
import { SchedulerPanel } from '../scheduler/SchedulerPanel'
import { UploadPanel } from '../upload/UploadPanel'

interface SessionUser {
  institution: string
  role: string
}

interface AppShellProps {
  user: SessionUser
  onLogout: () => void
}

const navItems = [
  { to: '/dashboard', label: 'Dashboard', summary: 'System pulse' },
  { to: '/upload', label: 'Upload', summary: 'Evidence intake' },
  { to: '/chat', label: 'Chat', summary: 'Compliance queries' },
  { to: '/scheduler', label: 'Scheduler', summary: 'Automation cadence' },
]

export function AppShell({ user, onLogout }: AppShellProps) {
  return (
    <div className="app-shell">
      <aside className="shell-sidebar">
        <div className="brand-block lift-fade">
          <p className="eyebrow">Premium Earthy Console</p>
          <h1>NAAC Intelligence</h1>
          <p className="sidebar-copy">
            A calm operations layer for institutional compliance, evidence
            ingestion, and review workflows.
          </p>
        </div>

        <nav className="nav-stack" aria-label="Primary navigation">
          {navItems.map((item, index) => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) =>
                isActive ? 'nav-chip nav-chip-active lift-fade' : 'nav-chip lift-fade'
              }
              style={{ animationDelay: `${0.08 * (index + 1)}s` }}
            >
              <span className="nav-chip-title">{item.label}</span>
              <span className="nav-chip-summary">{item.summary}</span>
            </NavLink>
          ))}
        </nav>

        <section className="sidebar-note glass-panel lift-fade">
          <p className="eyebrow">Current Session</p>
          <h2>{user.institution}</h2>
          <p>{user.role}</p>
          <button className="secondary-button" onClick={onLogout} type="button">
            Sign out
          </button>
        </section>
      </aside>

      <div className="shell-main">
        <header className="topbar glass-panel lift-fade">
          <div>
            <p className="eyebrow">Phase 6</p>
            <h2>Finalization And Verification</h2>
          </div>
          <div className="topbar-badges">
            <span className="info-pill">Vanilla CSS only</span>
            <span className="info-pill">React + TypeScript</span>
            <span className="info-pill">Operational surfaces live</span>
          </div>
        </header>

        <Routes>
          <Route path="/" element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard" element={<DashboardPanel user={user} />} />
          <Route path="/upload" element={<UploadPanel />} />
          <Route path="/chat" element={<ChatPanel />} />
          <Route path="/scheduler" element={<SchedulerPanel />} />
          <Route path="*" element={<Navigate to="/dashboard" replace />} />
        </Routes>
      </div>
    </div>
  )
}
