import { ChangeEvent, DragEvent, FormEvent, useEffect, useRef, useState } from 'react'

import {
  DocType,
  IngestJobStatus,
  getIngestJobStatus,
  startIngestDocument,
} from '../../services/api'

const loadingStages = [
  { id: 'queued', label: 'Queued for ingestion' },
  { id: 'extracting_pdf', label: 'Reading PDF pages' },
  { id: 'llm_sectioning', label: 'Meta Llama sectioning' },
  { id: 'stitching_sections', label: 'Stitching repeated sections' },
  { id: 'embedding_sections', label: 'Embedding 384-dimensional vectors' },
  { id: 'storing_chunks', label: 'Writing chunks to Supabase' },
  { id: 'completed', label: 'Section summaries ready' },
]

const docTypeOptions: Array<{ value: DocType; label: string; description: string }> = [
  {
    value: 'naac_requirement',
    label: 'NAAC Requirement',
    description: 'Use for official requirement PDFs and criterion source documents.',
  },
  {
    value: 'mvsr_evidence',
    label: 'MVSR Evidence',
    description: 'Use for institutional evidence, reports, and supporting records.',
  },
]

type UploadLaneState = {
  file: File | null
  isDragging: boolean
  errorMessage: string
  jobStatus: IngestJobStatus | null
}

function createInitialLaneState(): UploadLaneState {
  return {
    file: null,
    isDragging: false,
    errorMessage: '',
    jobStatus: null,
  }
}

function getCurrentStageIndex(jobStatus: IngestJobStatus | null): number {
  const index = loadingStages.findIndex((stage) => stage.id === jobStatus?.stage)
  return index === -1 ? 0 : index
}

function getProgressWidth(jobStatus: IngestJobStatus | null): string {
  if (!jobStatus) {
    return '0%'
  }

  const completedStages = getCurrentStageIndex(jobStatus) + 1
  return `${Math.round((completedStages / loadingStages.length) * 100)}%`
}

function isJobRunning(jobStatus: IngestJobStatus | null): boolean {
  return jobStatus?.status === 'queued' || jobStatus?.status === 'running'
}

export function UploadPanel() {
  const naacFileInputRef = useRef<HTMLInputElement | null>(null)
  const evidenceFileInputRef = useRef<HTMLInputElement | null>(null)
  const [workflowError, setWorkflowError] = useState('')
  const [lanes, setLanes] = useState<Record<DocType, UploadLaneState>>({
    naac_requirement: createInitialLaneState(),
    mvsr_evidence: createInitialLaneState(),
  })

  useEffect(() => {
    const activeStatuses = docTypeOptions
      .map((option) => ({
        docType: option.value,
        jobStatus: lanes[option.value].jobStatus,
      }))
      .filter(
        (entry) =>
          entry.jobStatus &&
          entry.jobStatus.status !== 'completed' &&
          entry.jobStatus.status !== 'failed',
      )

    if (!activeStatuses.length) {
      return undefined
    }

    const intervalId = window.setInterval(async () => {
      const results = await Promise.allSettled(
        activeStatuses.map((entry) => getIngestJobStatus(entry.jobStatus!.job_id)),
      )

      setLanes((current) => {
        const nextState = { ...current }

        results.forEach((result, index) => {
          const docType = activeStatuses[index].docType

          if (result.status === 'fulfilled') {
            nextState[docType] = {
              ...nextState[docType],
              errorMessage: '',
              jobStatus: result.value,
            }
            return
          }

          nextState[docType] = {
            ...nextState[docType],
            errorMessage:
              result.reason instanceof Error
                ? result.reason.message
                : 'Failed to poll ingestion status.',
          }
        })

        return nextState
      })
    }, 1200)

    return () => window.clearInterval(intervalId)
  }, [lanes])

  const updateLane = (docType: DocType, updates: Partial<UploadLaneState>) => {
    setLanes((current) => ({
      ...current,
      [docType]: {
        ...current[docType],
        ...updates,
      },
    }))
  }

  const getFileInputRef = (docType: DocType) =>
    docType === 'naac_requirement' ? naacFileInputRef : evidenceFileInputRef

  const handleFileSelection = (docType: DocType, event: ChangeEvent<HTMLInputElement>) => {
    const nextFile = event.target.files?.[0] ?? null
    updateLane(docType, {
      file: nextFile,
      errorMessage: '',
      jobStatus: null,
    })
    setWorkflowError('')
  }

  const handleDrop = (docType: DocType, event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    updateLane(docType, { isDragging: false })

    const nextFile = event.dataTransfer.files?.[0] ?? null
    if (!nextFile) {
      return
    }

    if (!nextFile.name.toLowerCase().endsWith('.pdf')) {
      updateLane(docType, {
        errorMessage: 'Only PDF files can be dropped into the Agent 1 intake zone.',
      })
      return
    }

    updateLane(docType, {
      file: nextFile,
      errorMessage: '',
      jobStatus: null,
    })
    setWorkflowError('')
  }

  const handleDragOver = (docType: DocType, event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    updateLane(docType, { isDragging: true })
  }

  const handleDragLeave = (docType: DocType, event: DragEvent<HTMLDivElement>) => {
    if (event.currentTarget.contains(event.relatedTarget as Node | null)) {
      return
    }

    updateLane(docType, { isDragging: false })
  }

  const openFilePicker = (docType: DocType) => {
    getFileInputRef(docType).current?.click()
  }

  const clearSelection = (docType: DocType) => {
    updateLane(docType, createInitialLaneState())
    getFileInputRef(docType).current?.setAttribute('value', '')
    if (getFileInputRef(docType).current) {
      getFileInputRef(docType).current!.value = ''
    }
    setWorkflowError('')
  }

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()

    const missingDocTypes = docTypeOptions
      .filter((option) => !lanes[option.value].file)
      .map((option) => option.label)

    if (missingDocTypes.length) {
      setWorkflowError(
        `Select both PDFs before starting parallel ingestion. Missing: ${missingDocTypes.join(', ')}.`,
      )
      return
    }

    setWorkflowError('')
    setLanes((current) => ({
      naac_requirement: {
        ...current.naac_requirement,
        errorMessage: '',
        jobStatus: null,
      },
      mvsr_evidence: {
        ...current.mvsr_evidence,
        errorMessage: '',
        jobStatus: null,
      },
    }))

    const submissions = await Promise.allSettled(
      docTypeOptions.map((option) =>
        startIngestDocument(lanes[option.value].file!, option.value),
      ),
    )

    setLanes((current) => {
      const nextState = { ...current }

      submissions.forEach((result, index) => {
        const docType = docTypeOptions[index].value
        if (result.status === 'fulfilled') {
          nextState[docType] = {
            ...nextState[docType],
            errorMessage: '',
            jobStatus: result.value,
          }
          return
        }

        nextState[docType] = {
          ...nextState[docType],
          jobStatus: null,
          errorMessage:
            result.reason instanceof Error
              ? result.reason.message
              : 'Upload failed during Agent 1 ingestion.',
        }
      })

      return nextState
    })

    if (submissions.some((submission) => submission.status === 'rejected')) {
      setWorkflowError(
        'One or more uploads could not be started. Review the lane errors below and retry.',
      )
    }
  }

  const allJobsRunning = docTypeOptions.some((option) => isJobRunning(lanes[option.value].jobStatus))
  const allResultsReady = docTypeOptions.every(
    (option) => lanes[option.value].jobStatus?.status === 'completed',
  )

  return (
    <section className="view-stack">
      <article className="view-hero glass-panel lift-fade">
        <div>
          <p className="eyebrow">Upload</p>
          <h2>Dual-document Agent 1 ingestion workspace</h2>
          <p>
            Upload the NAAC requirements PDF and the MVSR evidence PDF together.
            Agent 1 sections both documents in parallel, stitches repeated headings,
            embeds the resulting sections, and stores each stream independently in
            Supabase for later sectionwise comparison.
          </p>
        </div>
        <div className="hero-chip">POST /api/ingest x 2 + polling</div>
      </article>

      <form className="view-stack" onSubmit={handleSubmit}>
        <article className="glass-panel upload-form-card dual-ingest-overview">
          <div className="upload-form-header">
            <div>
              <p className="eyebrow">Comparison Intake</p>
              <h3>Prepare both documents for sectionwise analysis</h3>
            </div>
            <span className="info-pill">Parallel Agent 1 ingestion</span>
          </div>

          <div className="dual-ingest-summary">
            <div className="selected-file-card">
              <div>
                <p className="eyebrow">NAAC Requirement</p>
                <strong>
                  {lanes.naac_requirement.file?.name || 'Awaiting requirement PDF'}
                </strong>
                <p>
                  {lanes.naac_requirement.jobStatus
                    ? lanes.naac_requirement.jobStatus.message
                    : 'Select the governing NAAC requirement document.'}
                </p>
              </div>
              <span className="info-pill">
                {lanes.naac_requirement.jobStatus?.status || 'Idle'}
              </span>
            </div>

            <div className="selected-file-card">
              <div>
                <p className="eyebrow">MVSR Evidence</p>
                <strong>{lanes.mvsr_evidence.file?.name || 'Awaiting evidence PDF'}</strong>
                <p>
                  {lanes.mvsr_evidence.jobStatus
                    ? lanes.mvsr_evidence.jobStatus.message
                    : 'Select the institutional evidence document.'}
                </p>
              </div>
              <span className="info-pill">
                {lanes.mvsr_evidence.jobStatus?.status || 'Idle'}
              </span>
            </div>
          </div>

          {workflowError ? <p className="form-error">{workflowError}</p> : null}

          <div className="upload-actions">
            <button className="primary-button" disabled={allJobsRunning} type="submit">
              {allJobsRunning ? 'Parallel ingestion running...' : 'Start dual ingestion'}
            </button>
            <span className="helper-note">
              {allJobsRunning
                ? 'Both documents are being polled independently while Agent 1 processes them in parallel.'
                : allResultsReady
                  ? 'Both documents are ready for sectionwise comparison in the chatbot.'
                  : 'Both PDFs are required so the chat layer can compare requirement sections against evidence sections.'}
            </span>
          </div>
        </article>

        <section className="dual-upload-grid">
          {docTypeOptions.map((option) => {
            const lane = lanes[option.value]
            const result = lane.jobStatus?.result ?? null
            const currentStageIndex = getCurrentStageIndex(lane.jobStatus)
            const progressWidth = getProgressWidth(lane.jobStatus)
            const isUploading = isJobRunning(lane.jobStatus)

            return (
              <article className="glass-panel upload-lane-card" key={option.value}>
                <div className="upload-form-header">
                  <div>
                    <p className="eyebrow">{option.label}</p>
                    <h3>{option.description}</h3>
                  </div>
                  <span className="info-pill">
                    {lane.jobStatus ? lane.jobStatus.status : 'Ready'}
                  </span>
                </div>

                <input
                  ref={getFileInputRef(option.value)}
                  accept=".pdf,application/pdf"
                  className="sr-only"
                  onChange={(event) => handleFileSelection(option.value, event)}
                  type="file"
                />

                <div
                  className={
                    lane.isDragging
                      ? 'upload-dropzone upload-dropzone-active pulse-surface'
                      : 'upload-dropzone pulse-surface'
                  }
                  onClick={() => openFilePicker(option.value)}
                  onDragLeave={(event) => handleDragLeave(option.value, event)}
                  onDragOver={(event) => handleDragOver(option.value, event)}
                  onDrop={(event) => handleDrop(option.value, event)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault()
                      openFilePicker(option.value)
                    }
                  }}
                  role="button"
                  tabIndex={0}
                >
                  <div className="dropzone-icon">
                    {option.value === 'naac_requirement' ? 'NAAC' : 'MVSR'}
                  </div>
                  <h3>{lane.file ? lane.file.name : 'Drop a PDF or browse locally'}</h3>
                  <p>
                    {option.value === 'naac_requirement'
                      ? 'This document defines the expected section structure and compliance criteria.'
                      : 'This document provides the institutional evidence that will be compared against the requirement sections.'}
                  </p>
                  <div className="info-pill-row">
                    <span className="info-pill">Section extraction</span>
                    <span className="info-pill">Supabase chunks</span>
                  </div>
                </div>

                {lane.file ? (
                  <div className="selected-file-card">
                    <div>
                      <p className="eyebrow">Selected File</p>
                      <strong>{lane.file.name}</strong>
                      <p>{Math.max(1, Math.round(lane.file.size / 1024))} KB</p>
                    </div>
                    <button
                      className="secondary-button"
                      onClick={() => clearSelection(option.value)}
                      type="button"
                    >
                      Clear
                    </button>
                  </div>
                ) : null}

                {lane.errorMessage ? <p className="form-error">{lane.errorMessage}</p> : null}

                <div className="progress-track" aria-hidden="true">
                  <div className="progress-bar" style={{ width: progressWidth }} />
                </div>

                <ul className="stage-list">
                  {loadingStages.map((stage, index) => {
                    const stageClassName =
                      lane.jobStatus?.stage === stage.id
                        ? 'stage-item stage-item-active'
                        : lane.jobStatus && index < currentStageIndex
                          ? 'stage-item stage-item-complete'
                          : 'stage-item'

                    return (
                      <li className={stageClassName} key={`${option.value}-${stage.id}`}>
                        {stage.label}
                      </li>
                    )
                  })}
                </ul>

                {lane.jobStatus ? (
                  <div
                    className={
                      lane.jobStatus.status === 'failed'
                        ? 'ingest-result-card ingest-result-card-error'
                        : 'ingest-result-card'
                    }
                  >
                    <p className="eyebrow">Backend Status</p>
                    <h4>{lane.jobStatus.message}</h4>
                    <p>
                      Current stage: <strong>{lane.jobStatus.stage}</strong>
                    </p>
                    {lane.jobStatus.error ? <p>{lane.jobStatus.error}</p> : null}
                    {result ? (
                      <p>
                        {result.total_sections} sections extracted for{' '}
                        {result.doc_type === 'naac_requirement' ? 'NAAC' : 'MVSR'}.
                      </p>
                    ) : null}
                  </div>
                ) : (
                  <div className="ingest-result-card ingest-result-card-muted">
                    <p className="eyebrow">Awaiting Upload</p>
                    <h4>{isUploading ? 'Preparing job...' : 'Lane is ready for upload'}</h4>
                    <p>
                      Choose the {option.label.toLowerCase()} PDF, then start the dual
                      ingestion run when both lanes are populated.
                    </p>
                  </div>
                )}
              </article>
            )
          })}
        </section>
      </form>

      <section className="dual-summary-grid">
        {docTypeOptions.map((option) => {
          const result = lanes[option.value].jobStatus?.result ?? null

          return (
            <article className="glass-panel content-card" key={`summary-${option.value}`}>
              <div className="upload-form-header">
                <div>
                  <p className="eyebrow">
                    {option.value === 'naac_requirement'
                      ? 'NAAC Section Summaries'
                      : 'MVSR Section Summaries'}
                  </p>
                  <h3>{option.label} stitched output</h3>
                </div>
                {result ? (
                  <span className="info-pill">{result.total_sections} sections</span>
                ) : null}
              </div>

              {result ? (
                <div className="section-summary-grid">
                  {result.sections.map((section) => (
                    <article
                      className="section-summary-card"
                      key={`${option.value}-${section.section_header}-${section.page_range}`}
                    >
                      <div className="section-summary-topline">
                        <strong>{section.section_header}</strong>
                        <span className="info-pill">
                          {section.page_range || 'Page range pending'}
                        </span>
                      </div>
                      <p>{section.content_preview}</p>
                      <div className="summary-meta-row">
                        <span>{section.word_count} words</span>
                        <span>
                          {result.doc_type === 'naac_requirement' ? 'Requirement' : 'Evidence'}
                        </span>
                      </div>
                    </article>
                  ))}
                </div>
              ) : (
                <p className="empty-state-copy">
                  Upload both PDFs to render section summaries for this document lane.
                </p>
              )}
            </article>
          )
        })}
      </section>
    </section>
  )
}
