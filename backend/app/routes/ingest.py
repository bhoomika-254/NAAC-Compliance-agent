"""
Ingestion route for POST /api/ingest.

Handles PDF upload and triggers Agent 1.
"""

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile

from app.dependencies import get_agent_one_ingestion_service_factory, get_ingest_job_store
from app.models.schemas import DocType, IngestJobStatusResponse
from app.services.ingest_jobs import IngestJobStore
from app.services.ingestion import AgentOneIngestionService

router = APIRouter(prefix="/api", tags=["ingestion"])


@router.post("/ingest", response_model=IngestJobStatusResponse, status_code=202)
async def ingest_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF file to ingest"),
    doc_type: DocType = Form(..., description="naac_requirement or mvsr_evidence"),
    service_factory=Depends(get_agent_one_ingestion_service_factory),
    job_store: IngestJobStore = Depends(get_ingest_job_store),
):
    """
    Ingest a PDF document through the Agent 1 pipeline.

    Phase 4 activates Agent 1 section stitching, embedding generation, and
    storage in the Supabase vector table with pollable job progress.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    file_bytes = await file.read()
    job_status = job_store.create_job(file_name=file.filename, doc_type=doc_type)

    background_tasks.add_task(
        _run_ingestion_job,
        job_id=job_status.job_id,
        file_name=file.filename,
        file_bytes=file_bytes,
        doc_type=doc_type,
        service_factory=service_factory,
        job_store=job_store,
    )

    return job_status


@router.get("/ingest/{job_id}", response_model=IngestJobStatusResponse)
async def get_ingest_job(job_id: str, job_store: IngestJobStore = Depends(get_ingest_job_store)):
    """Fetch the current ingestion job status for frontend polling."""
    job_status = job_store.get_job(job_id)

    if job_status is None:
        raise HTTPException(status_code=404, detail="Ingestion job not found.")

    return job_status


def _run_ingestion_job(
    *,
    job_id: str,
    file_name: str,
    file_bytes: bytes,
    doc_type: DocType,
    service_factory,
    job_store: IngestJobStore,
) -> None:
    """Execute Agent 1 ingestion in the background and persist job state."""
    try:
        ingestion_service: AgentOneIngestionService = service_factory()
        result = ingestion_service.ingest_document(
            file_name=file_name,
            file_bytes=file_bytes,
            doc_type=doc_type,
            progress_callback=lambda stage, message: job_store.mark_running(
                job_id=job_id,
                stage=stage,
                message=message,
            ),
        )
        job_store.mark_completed(job_id=job_id, result=result)
    except Exception as exc:  # pragma: no cover - exercised by runtime integrations
        job_store.mark_failed(
            job_id=job_id,
            error=str(exc) or "Agent 1 ingestion failed.",
        )
