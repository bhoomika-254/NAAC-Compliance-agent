import { FormEvent, useEffect, useState } from 'react'

import {
  SchedulerJob,
  createSchedulerJob,
  deleteSchedulerJob,
  getSchedulerJobs,
  toggleSchedulerJob,
} from '../../services/api'

const schedulerMoments = [
  { title: 'Weekly evidence refresh', detail: 'Use cron like `0 9 * * 1` for a Monday morning sync.' },
  { title: 'Nightly query-store sweep', detail: 'Use `0 0 * * *` to stage regular document checks.' },
  { title: 'Frequent sprint cadence', detail: 'Use patterns like `*/30 * * * *` while auditing rapidly.' },
]

export function SchedulerPanel() {
  const [jobs, setJobs] = useState<SchedulerJob[]>([])
  const [jobName, setJobName] = useState('Nightly compliance sweep')
  const [cronExpression, setCronExpression] = useState('0 0 * * *')
  const [targetUrl, setTargetUrl] = useState('')
  const [enabled, setEnabled] = useState(true)
  const [errorMessage, setErrorMessage] = useState('')
  const [isLoading, setIsLoading] = useState(true)
  const [isSubmitting, setIsSubmitting] = useState(false)

  async function loadJobs() {
    try {
      const nextJobs = await getSchedulerJobs()
      setJobs(nextJobs)
      setErrorMessage('')
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : 'Failed to load scheduler jobs.')
    } finally {
      setIsLoading(false)
    }
  }

  useEffect(() => {
    loadJobs()
  }, [])

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setIsSubmitting(true)
    setErrorMessage('')

    try {
      await createSchedulerJob(
        jobName,
        cronExpression,
        enabled,
        targetUrl.trim() || undefined,
      )
      setJobName('Nightly compliance sweep')
      setCronExpression('0 0 * * *')
      setTargetUrl('')
      setEnabled(true)
      await loadJobs()
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : 'Failed to create scheduler job.')
    } finally {
      setIsSubmitting(false)
    }
  }

  const handleToggle = async (jobId: string) => {
    try {
      const updatedJob = await toggleSchedulerJob(jobId)
      setJobs((currentJobs) =>
        currentJobs.map((job) => (job.job_id === jobId ? updatedJob : job)),
      )
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : 'Failed to toggle scheduler job.')
    }
  }

  const handleDelete = async (jobId: string) => {
    try {
      await deleteSchedulerJob(jobId)
      setJobs((currentJobs) => currentJobs.filter((job) => job.job_id !== jobId))
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : 'Failed to delete scheduler job.')
    }
  }

  return (
    <section className="view-stack">
      <article className="view-hero glass-panel lift-fade">
        <div>
          <p className="eyebrow">Scheduler</p>
          <h2>Automation cadence planning</h2>
          <p>
            Create, toggle, and remove scheduler jobs from the live `/api/scheduler`
            endpoints. This surface now reflects the actual backend state instead of
            a visual placeholder.
          </p>
        </div>
        <div className="hero-chip">/api/scheduler</div>
      </article>

      <section className="two-column-grid">
        <article className="glass-panel content-card">
          <p className="eyebrow">Cadence Library</p>
          <h3>Schedule presets</h3>
          <div className="timeline-list">
            {schedulerMoments.map((moment) => (
              <div key={moment.title}>
                <strong>{moment.title}</strong>
                <p>{moment.detail}</p>
              </div>
            ))}
          </div>
        </article>

        <article className="glass-panel content-card">
          <p className="eyebrow">Create Job</p>
          <h3>Register a scheduler cadence</h3>
          <form className="scheduler-form" onSubmit={handleSubmit}>
            <label className="field-group">
              Job name
              <input onChange={(event) => setJobName(event.target.value)} value={jobName} />
            </label>

            <label className="field-group">
              Cron expression
              <input
                onChange={(event) => setCronExpression(event.target.value)}
                placeholder="0 0 * * *"
                value={cronExpression}
              />
            </label>

            <label className="field-group">
              Target URL
              <input
                onChange={(event) => setTargetUrl(event.target.value)}
                placeholder="https://example.edu/compliance-feed"
                value={targetUrl}
              />
            </label>

            <label className="scheduler-checkbox">
              <input
                checked={enabled}
                onChange={(event) => setEnabled(event.target.checked)}
                type="checkbox"
              />
              Start this job enabled
            </label>

            {errorMessage ? <p className="form-error">{errorMessage}</p> : null}

            <div className="upload-actions">
              <button className="primary-button" disabled={isSubmitting} type="submit">
                {isSubmitting ? 'Creating job...' : 'Create scheduler job'}
              </button>
              <button className="secondary-button" onClick={loadJobs} type="button">
                Refresh jobs
              </button>
            </div>
          </form>
        </article>
      </section>

      <article className="glass-panel content-card">
        <div className="upload-form-header">
          <div>
            <p className="eyebrow">Registered Jobs</p>
            <h3>Current backend scheduler state</h3>
          </div>
          <span className="info-pill">{isLoading ? 'Loading...' : `${jobs.length} jobs`}</span>
        </div>

        {jobs.length ? (
          <div className="scheduler-job-grid">
            {jobs.map((job) => (
              <article className="scheduler-job-card" key={job.job_id}>
                <div className="section-summary-topline">
                  <strong>{job.job_name}</strong>
                  <span className={job.enabled ? 'status-badge status-badge-compliant' : 'status-badge'}>
                    {job.enabled ? 'Enabled' : 'Paused'}
                  </span>
                </div>
                <p>Cron: {job.cron_expression}</p>
                <p>Target URL: {job.target_url || 'Not provided'}</p>
                <p>Status: {job.status}</p>
                <p>Next run: {job.next_run ? new Date(job.next_run).toLocaleString() : 'Not scheduled'}</p>
                <div className="scheduler-job-actions">
                  <button className="secondary-button" onClick={() => handleToggle(job.job_id)} type="button">
                    {job.enabled ? 'Pause' : 'Enable'}
                  </button>
                  <button className="secondary-button" onClick={() => handleDelete(job.job_id)} type="button">
                    Delete
                  </button>
                </div>
              </article>
            ))}
          </div>
        ) : (
          <p className="empty-state-copy">
            {isLoading
              ? 'Loading scheduler jobs from the backend.'
              : 'No jobs have been created yet. Use the form above to register one.'}
          </p>
        )}
      </article>
    </section>
  )
}
