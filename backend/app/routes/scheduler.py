"""
Scheduler routes under /api/scheduler.

Manage placeholder cron jobs for future NAAC update sweeps.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_scheduler_service
from app.models.schemas import (
    SchedulerJobRequest,
    SchedulerJobResponse,
    SchedulerListResponse,
)
from app.services.scheduler import SchedulerService

router = APIRouter(prefix="/api/scheduler", tags=["scheduler"])
logger = logging.getLogger(__name__)


@router.get("/", response_model=SchedulerListResponse)
async def list_jobs(scheduler_service: SchedulerService = Depends(get_scheduler_service)):
    """List all registered scheduler jobs."""
    jobs = scheduler_service.list_jobs()
    logger.info("Listed %s scheduler jobs.", len(jobs))
    return SchedulerListResponse(jobs=jobs)


@router.post("/", response_model=SchedulerJobResponse)
async def create_job(
    request: SchedulerJobRequest,
    scheduler_service: SchedulerService = Depends(get_scheduler_service),
):
    """Create a new scheduler job for future NAAC update sweeping."""
    try:
        return scheduler_service.create_job(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/{job_id}")
async def delete_job(job_id: str, scheduler_service: SchedulerService = Depends(get_scheduler_service)):
    """Delete a scheduler job by ID."""
    try:
        scheduler_service.delete_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"status": "deleted", "job_id": job_id}


@router.put("/{job_id}/toggle", response_model=SchedulerJobResponse)
async def toggle_job(job_id: str, scheduler_service: SchedulerService = Depends(get_scheduler_service)):
    """Toggle a scheduler job on or off."""
    try:
        return scheduler_service.toggle_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found.")
