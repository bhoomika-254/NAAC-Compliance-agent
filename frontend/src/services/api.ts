/**
 * API service layer for communicating with the FastAPI backend.
 * All backend calls go through this module.
 */

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000/api'

function devLog(message: string, payload?: unknown) {
  if (import.meta.env.DEV) {
    console.info(`[api] ${message}`, payload)
  }
}

function devError(message: string, payload?: unknown) {
  if (import.meta.env.DEV) {
    console.error(`[api] ${message}`, payload)
  }
}

// Types matching backend Pydantic schemas

export type DocType = 'naac_requirement' | 'mvsr_evidence'

export type ComplianceStatus =
  | 'compliant'
  | 'partially_compliant'
  | 'non_compliant'
  | 'insufficient_evidence'

export interface SectionSummary {
  section_header: string
  content_preview: string
  page_range: string
  word_count: number
}

export interface IngestResponse {
  status: string
  message: string
  doc_type: DocType
  total_sections: number
  sections: SectionSummary[]
}

export interface IngestJobStatus {
  job_id: string
  status: 'queued' | 'running' | 'completed' | 'failed'
  stage: string
  message: string
  file_name: string
  doc_type: DocType
  result: IngestResponse | null
  error: string | null
  updated_at: string
}

export interface QueryResponse {
  naac_requirement: string
  mvsr_evidence: string
  compliance_analysis: string
  recommendations: string[]
  status: ComplianceStatus
  section_header: string
  requirement_section_header: string
  evidence_section_header: string
  alignment_strategy: string
  confidence_score: number
}

export interface HealthResponse {
  status: string
  total_chunks: number
  naac_chunks: number
  mvsr_chunks: number
  database_reachable: boolean
  database_message: string
  ingestion_pipeline_ready: boolean
  query_pipeline_ready: boolean
  llm_model: string
  embedding_model: string
  timestamp: string
}

export interface SchedulerJob {
  job_id: string
  job_name: string
  cron_expression: string
  enabled: boolean
  target_url: string | null
  last_run: string | null
  next_run: string | null
  status: string
}

// API functions

export async function startIngestDocument(
  file: File,
  docType: DocType,
): Promise<IngestJobStatus> {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('doc_type', docType)

  const res = await fetch(`${API_BASE}/ingest`, {
    method: 'POST',
    body: formData,
  })

  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || 'Ingestion failed')
  }

  return res.json()
}

export async function getIngestJobStatus(jobId: string): Promise<IngestJobStatus> {
  const res = await fetch(`${API_BASE}/ingest/${jobId}`)

  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || 'Failed to fetch ingestion status')
  }

  return res.json()
}

export async function queryCompliance(query: string): Promise<QueryResponse> {
  devLog('Submitting compliance query', { query })
  const res = await fetch(`${API_BASE}/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query }),
  })

  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    devError('Compliance query failed', err)
    throw new Error(err.detail || 'Query failed')
  }

  const payload = await res.json()
  devLog('Compliance query succeeded', {
    section_header: payload.section_header,
    requirement_section_header: payload.requirement_section_header,
    evidence_section_header: payload.evidence_section_header,
    alignment_strategy: payload.alignment_strategy,
    status: payload.status,
    confidence_score: payload.confidence_score,
  })
  return payload
}

export async function getHealth(): Promise<HealthResponse> {
  devLog('Fetching health snapshot')
  const res = await fetch(`${API_BASE}/health`)
  if (!res.ok) {
    devError('Health snapshot failed')
    throw new Error('Health check failed')
  }
  const payload = await res.json()
  devLog('Health snapshot succeeded', payload)
  return payload
}

export async function getSchedulerJobs(): Promise<SchedulerJob[]> {
  devLog('Fetching scheduler jobs')
  const res = await fetch(`${API_BASE}/scheduler/`)
  if (!res.ok) {
    devError('Fetching scheduler jobs failed')
    throw new Error('Failed to fetch scheduler jobs')
  }
  const data = await res.json()
  devLog('Scheduler jobs fetched', { count: data.jobs?.length ?? 0 })
  return data.jobs
}

export async function createSchedulerJob(
  jobName: string,
  cronExpression: string,
  enabled: boolean = true,
  targetUrl?: string,
): Promise<SchedulerJob> {
  devLog('Creating scheduler job', { jobName, cronExpression, enabled, targetUrl })
  const res = await fetch(`${API_BASE}/scheduler/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      job_name: jobName,
      cron_expression: cronExpression,
      enabled,
      target_url: targetUrl,
    }),
  })

  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    devError('Creating scheduler job failed', err)
    throw new Error(err.detail || 'Failed to create scheduler job')
  }
  const payload = await res.json()
  devLog('Scheduler job created', payload)
  return payload
}

export async function deleteSchedulerJob(jobId: string): Promise<void> {
  devLog('Deleting scheduler job', { jobId })
  const res = await fetch(`${API_BASE}/scheduler/${jobId}`, {
    method: 'DELETE',
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    devError('Deleting scheduler job failed', err)
    throw new Error(err.detail || 'Failed to delete scheduler job')
  }
}

export async function toggleSchedulerJob(jobId: string): Promise<SchedulerJob> {
  devLog('Toggling scheduler job', { jobId })
  const res = await fetch(`${API_BASE}/scheduler/${jobId}/toggle`, {
    method: 'PUT',
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    devError('Toggling scheduler job failed', err)
    throw new Error(err.detail || 'Failed to toggle scheduler job')
  }
  const payload = await res.json()
  devLog('Scheduler job toggled', payload)
  return payload
}
