"""In-memory ingestion job tracking for frontend polling."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from threading import Lock
import uuid

from app.models.schemas import DocType, IngestJobStatusResponse, IngestResponse


@dataclass
class IngestJob:
    """Mutable ingestion job state."""

    job_id: str
    file_name: str
    doc_type: DocType
    status: str
    stage: str
    message: str
    created_at: datetime
    updated_at: datetime
    result: IngestResponse | None = None
    error: str | None = None


class IngestJobStore:
    """Thread-safe in-memory ingestion job store."""

    def __init__(self) -> None:
        self._jobs: dict[str, IngestJob] = {}
        self._lock = Lock()

    def create_job(self, *, file_name: str, doc_type: DocType) -> IngestJobStatusResponse:
        """Create a queued ingestion job and return its API view."""
        job_id = str(uuid.uuid4())
        now = datetime.utcnow()
        job = IngestJob(
            job_id=job_id,
            file_name=file_name,
            doc_type=doc_type,
            status="queued",
            stage="queued",
            message="Queued for Agent 1 ingestion.",
            created_at=now,
            updated_at=now,
        )

        with self._lock:
            self._jobs[job_id] = job

        return self._to_response(job)

    def mark_running(self, *, job_id: str, stage: str, message: str) -> None:
        """Update a job to a running state."""
        with self._lock:
            job = self._jobs[job_id]
            job.status = "running"
            job.stage = stage
            job.message = message
            job.updated_at = datetime.utcnow()

    def mark_completed(self, *, job_id: str, result: IngestResponse) -> None:
        """Mark a job as completed with a final ingest response."""
        with self._lock:
            job = self._jobs[job_id]
            job.status = "completed"
            job.stage = "completed"
            job.message = result.message
            job.result = result
            job.error = None
            job.updated_at = datetime.utcnow()

    def mark_failed(self, *, job_id: str, error: str) -> None:
        """Mark a job as failed."""
        with self._lock:
            job = self._jobs[job_id]
            job.status = "failed"
            job.stage = "failed"
            job.message = error
            job.error = error
            job.updated_at = datetime.utcnow()

    def get_job(self, job_id: str) -> IngestJobStatusResponse | None:
        """Return a job status response if the job exists."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return self._to_response(job)

    def _to_response(self, job: IngestJob) -> IngestJobStatusResponse:
        """Convert internal job state into the API contract."""
        return IngestJobStatusResponse(
            job_id=job.job_id,
            status=job.status,
            stage=job.stage,
            message=job.message,
            file_name=job.file_name,
            doc_type=job.doc_type,
            result=job.result,
            error=job.error,
            updated_at=job.updated_at,
        )
