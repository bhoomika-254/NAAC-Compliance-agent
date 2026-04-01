"""
Health route for GET /api/health.

Returns system status and placeholder database statistics.
"""

import logging

from fastapi import APIRouter, Depends

from app.dependencies import get_health_service_factory
from app.models.schemas import HealthResponse
from app.services.health import SystemHealthService

router = APIRouter(prefix="/api", tags=["health"])
logger = logging.getLogger(__name__)


@router.get("/health", response_model=HealthResponse)
async def health_check(health_service_factory=Depends(get_health_service_factory)):
    """Return current backend operational health without crashing on dependency failures."""
    health_service: SystemHealthService = health_service_factory()
    snapshot = health_service.get_health_snapshot()
    logger.info("Health endpoint returned status '%s'.", snapshot.status)
    return snapshot
