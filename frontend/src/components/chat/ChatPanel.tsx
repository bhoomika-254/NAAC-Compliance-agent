import { FormEvent, useMemo, useState } from 'react'

import { QueryResponse, queryCompliance } from '../../services/api'

const promptExamples = [
  'Compare section 3.2 research publications against institutional evidence.',
  'Show likely gaps for Criterion 2.4 faculty quality.',
  'Summarize compliance risk in research and extension sections.',
]

const statusLabels: Record<QueryResponse['status'], string> = {
  compliant: 'Compliant',
  partially_compliant: 'Partially Compliant',
  non_compliant: 'Non-Compliant',
  insufficient_evidence: 'Insufficient Evidence',
}

export function ChatPanel() {
  const [query, setQuery] = useState(promptExamples[0])
  const [response, setResponse] = useState<QueryResponse | null>(null)
  const [errorMessage, setErrorMessage] = useState('')
  const [isLoading, setIsLoading] = useState(false)

  const statusLabel = useMemo(() => {
    if (!response) {
      return 'Awaiting Query'
    }

    return statusLabels[response.status]
  }, [response])

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()

    if (!query.trim()) {
      setResponse(null)
      setErrorMessage('Enter a natural language compliance question before querying Agent 2 and Agent 3.')
      return
    }

    setIsLoading(true)
    setResponse(null)
    setErrorMessage('')

    try {
      const nextResponse = await queryCompliance(query.trim())
      setResponse(nextResponse)
    } catch (error) {
      setResponse(null)
      setErrorMessage(error instanceof Error ? error.message : 'Query execution failed.')
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <section className="view-stack">
      <article className="view-hero glass-panel lift-fade">
        <div>
          <p className="eyebrow">Chat</p>
          <h2>Natural language compliance interface</h2>
          <p>
            Ask for a comparison, gap analysis, or section-level review. Agent 2 routes
            the request to requirement and evidence chunks, then Agent 3 generates a
            structured NAAC compliance response.
          </p>
        </div>
        <div className="hero-chip">POST /api/query</div>
      </article>

      <section className="chat-workspace">
        <article className="glass-panel content-card query-composer">
          <div className="upload-form-header">
            <div>
              <p className="eyebrow">Prompt Rail</p>
              <h3>Compose a compliance question</h3>
            </div>
            <span className="info-pill">Agent 2 + Agent 3</span>
          </div>

          <form className="chat-form" onSubmit={handleSubmit}>
            <label className="query-label" htmlFor="naac-query">
              Natural language query
            </label>
            <textarea
              className="query-textarea"
              id="naac-query"
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Compare section 3.2 against institutional evidence..."
              rows={6}
              value={query}
            />

            <div className="prompt-list">
              {promptExamples.map((prompt) => (
                <button
                  className="prompt-chip"
                  key={prompt}
                  onClick={() => setQuery(prompt)}
                  type="button"
                >
                  {prompt}
                </button>
              ))}
            </div>

            {errorMessage ? <p className="form-error">{errorMessage}</p> : null}

            <div className="upload-actions">
              <button className="primary-button" disabled={isLoading} type="submit">
                {isLoading ? 'Generating analysis...' : 'Run compliance query'}
              </button>
              <span className="helper-note">
                {isLoading
                  ? 'Agent 2 is routing context and Agent 3 is generating the response.'
                  : 'The result will include requirement text, evidence text, status, and recommendations.'}
              </span>
            </div>
          </form>
        </article>

        <article className="glass-panel response-preview live-response-card">
          <p className="eyebrow">Live Response Status</p>
          <h3>Query outcome snapshot</h3>
          <div className="status-panel">
            <span
              className={
                response ? `status-badge status-badge-${response.status}` : 'status-badge'
              }
            >
              {statusLabel}
            </span>
            <div className="status-metadata">
              <strong>{response?.section_header || 'No section resolved yet'}</strong>
              <p>
                Confidence score:{' '}
                <span>{response ? `${Math.round(response.confidence_score * 100)}%` : 'Pending'}</span>
              </p>
              <p>
                Alignment:{' '}
                <span>{response ? response.alignment_strategy.replace(/_/g, ' ') : 'Pending'}</span>
              </p>
            </div>
          </div>
          <div className="response-block">
            <strong>Analysis state</strong>
            <p>
              {response
                ? 'The response below is coming from the live backend query pipeline.'
                : 'Submit a question to render the structured Agent 3 output canvas.'}
            </p>
          </div>
        </article>
      </section>

      {response ? (
        <>
          <section className="comparison-grid">
            <article className="glass-panel comparison-card">
              <p className="eyebrow">Matched Requirement Section</p>
              <h3>{response.requirement_section_header || 'No requirement section resolved'}</h3>
              <p>
                Agent 2 selected this NAAC section as the governing comparison target
                for the current question.
              </p>
            </article>

            <article className="glass-panel comparison-card">
              <p className="eyebrow">Matched Evidence Section</p>
              <h3>{response.evidence_section_header || 'No evidence section resolved'}</h3>
              <p>
                Agent 2 selected this MVSR evidence section as the institutional
                counterpart for comparison.
              </p>
            </article>
          </section>

          <section className="comparison-grid">
            <article className="glass-panel comparison-card">
              <p className="eyebrow">Requirement</p>
              <h3>NAAC requirement context</h3>
              <p>{response.naac_requirement}</p>
            </article>

            <article className="glass-panel comparison-card">
              <p className="eyebrow">Evidence</p>
              <h3>Institutional evidence context</h3>
              <p>{response.mvsr_evidence}</p>
            </article>
          </section>

          <section className="two-column-grid">
            <article className="glass-panel content-card analysis-card">
              <p className="eyebrow">Gap Analysis</p>
              <h3>Structured compliance reading</h3>
              <p>{response.compliance_analysis}</p>
            </article>

            <article className="glass-panel content-card analysis-card">
              <p className="eyebrow">Recommendations</p>
              <h3>Actionable next steps</h3>
              <ul className="content-list recommendation-list">
                {response.recommendations.map((recommendation) => (
                  <li key={recommendation}>{recommendation}</li>
                ))}
              </ul>
            </article>
          </section>
        </>
      ) : (
        <article className="glass-panel content-card">
          <p className="eyebrow">Response Canvas</p>
          <h3>Requirement vs. evidence comparison</h3>
          <p className="empty-state-copy">
            Once you run a query, this area will render the routed requirement text,
            institutional evidence, compliance status, and actionable recommendations.
          </p>
        </article>
      )}
    </section>
  )
}
