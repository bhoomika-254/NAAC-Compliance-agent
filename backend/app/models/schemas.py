"""
Pydantic schemas for API request and response models.

These models define the JSON contract between the React frontend
and the FastAPI backend.
"""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DocType(str, Enum):
    """Document type enum matching the Supabase doc_type column."""

    NAAC_REQUIREMENT = "naac_requirement"
    MVSR_EVIDENCE = "mvsr_evidence"


class ComplianceStatus(str, Enum):
    """Compliance status categories for gap analysis output."""

    COMPLIANT = "compliant"
    PARTIALLY_COMPLIANT = "partially_compliant"
    NON_COMPLIANT = "non_compliant"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class IngestRequest(BaseModel):
    """Request model for POST /api/ingest metadata."""

    doc_type: DocType = Field(..., description="Type of document being ingested")


class SectionSummary(BaseModel):
    """A single section extracted by Agent 1 during ingestion."""

    section_header: str = Field(..., description="Heading title for the section")
    content_preview: str = Field(..., description="First 200 chars of the section content")
    page_range: str = Field("", description="Approximate page range, for example 5-35")
    word_count: int = Field(0, description="Total word count of the stitched section")


class IngestResponse(BaseModel):
    """Response model for POST /api/ingest."""

    status: str = Field(..., description="success or error")
    message: str = Field(..., description="Human-readable status message")
    doc_type: DocType = Field(..., description="Type of document that was ingested")
    total_sections: int = Field(0, description="Number of sections extracted by Agent 1")
    sections: list[SectionSummary] = Field(default_factory=list, description="Section summaries")


class IngestJobStatusResponse(BaseModel):
    """Polling response model for Phase 4 ingestion jobs."""

    job_id: str = Field(..., description="Unique ingestion job identifier")
    status: str = Field(..., description="queued, running, completed, or failed")
    stage: str = Field(..., description="Current backend processing stage")
    message: str = Field(..., description="Human-readable progress message")
    file_name: str = Field(..., description="Original uploaded PDF filename")
    doc_type: DocType = Field(..., description="Type of document being ingested")
    result: Optional[IngestResponse] = Field(None, description="Final ingest response when complete")
    error: Optional[str] = Field(None, description="Failure message when status is failed")
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class QueryRequest(BaseModel):
    """Request model for POST /api/query."""

    query: str = Field(..., description="Natural language query, for example compare section 3")


class QueryResponse(BaseModel):
    """Response model for POST /api/query."""

    naac_requirement: str = Field("", description="Relevant NAAC requirement text")
    mvsr_evidence: str = Field("", description="Matching institutional evidence text")
    compliance_analysis: str = Field("", description="Detailed gap analysis")
    recommendations: list[str] = Field(default_factory=list, description="Actionable recommendations")
    status: ComplianceStatus = Field(
        ComplianceStatus.INSUFFICIENT_EVIDENCE,
        description="Overall compliance status",
    )
    section_header: str = Field("", description="The section that was analyzed")
    requirement_section_header: str = Field(
        "",
        description="The exact NAAC requirement section matched for the comparison",
    )
    evidence_section_header: str = Field(
        "",
        description="The exact MVSR evidence section matched for the comparison",
    )
    alignment_strategy: str = Field(
        "",
        description="How Agent 2 aligned the requirement and evidence sections",
    )
    confidence_score: float = Field(0.0, description="Agent confidence score from 0 to 1")


class HealthResponse(BaseModel):
    """Response model for GET /api/health."""

    status: str = Field("ok", description="Service health status")
    total_chunks: int = Field(0, description="Total chunks stored in Supabase")
    naac_chunks: int = Field(0, description="NAAC requirement chunk count")
    mvsr_chunks: int = Field(0, description="MVSR evidence chunk count")
    database_reachable: bool = Field(False, description="Whether the query store is reachable")
    database_message: str = Field("", description="Operational note about database connectivity")
    ingestion_pipeline_ready: bool = Field(False, description="Whether Agent 1 can run end to end")
    query_pipeline_ready: bool = Field(False, description="Whether Agents 2 and 3 can run end to end")
    llm_model: str = Field("", description="Configured LLM model ID")
    embedding_model: str = Field("", description="Configured embedding model ID")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class SchedulerJobRequest(BaseModel):
    """Request model for creating or updating a scheduler job."""

    job_name: str = Field(..., description="Name for the scheduled job")
    cron_expression: str = Field(..., description="Cron expression for scheduling")
    enabled: bool = Field(True, description="Whether the job is active")
    target_url: Optional[str] = Field(None, description="URL to sweep for NAAC updates")


class SchedulerJobResponse(BaseModel):
    """Response model for scheduler endpoints."""

    job_id: str = Field(..., description="Unique job identifier")
    job_name: str = Field(..., description="Name of the job")
    cron_expression: str = Field(..., description="Cron schedule")
    enabled: bool = Field(True)
    target_url: Optional[str] = Field(None, description="Optional URL this cadence targets")
    last_run: Optional[datetime] = None
    next_run: Optional[datetime] = None
    status: str = Field("idle", description="idle, running, or error")


class SchedulerListResponse(BaseModel):
    """Response model listing all scheduler jobs."""

    jobs: list[SchedulerJobResponse] = Field(default_factory=list)
