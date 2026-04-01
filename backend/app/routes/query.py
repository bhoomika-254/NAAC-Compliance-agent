"""
Query route for POST /api/query.

Handles natural language queries through Agent 2 and Agent 3.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.dependencies import get_compliance_query_service_factory
from app.models.schemas import QueryRequest, QueryResponse
from app.services.query_generation import ComplianceQueryService

router = APIRouter(prefix="/api", tags=["query"])
logger = logging.getLogger(__name__)


@router.post("/query", response_model=QueryResponse)
async def query_compliance(
    request: QueryRequest,
    query_service_factory=Depends(get_compliance_query_service_factory),
):
    """
    Process a natural language compliance query.

    Phase 5 routes the query through Agent 2 retrieval and Agent 3 generation
    to produce structured NAAC gap analysis against stored vector chunks.
    """
    if not request.query.strip():
        logger.warning("Rejected blank query request before initializing Agent 2/3 services.")
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    logger.info("Starting query pipeline for prompt: %s", request.query.strip()[:120])

    try:
        query_service: ComplianceQueryService = query_service_factory()
        response = query_service.answer_query(request.query)
        logger.info(
            "Completed query pipeline for section '%s' with status '%s' and confidence %.2f",
            response.section_header,
            response.status.value,
            response.confidence_score,
        )
        return response
    except ValueError as exc:
        logger.warning("Query pipeline returned a recoverable error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        logger.exception("Query pipeline could not reach the configured query store.")
        raise HTTPException(
            status_code=503,
            detail=(
                "Supabase/Postgres query store is unavailable. "
                "Check SUPABASE_DB_URL and database reachability."
            ),
        ) from exc
    except Exception as exc:  # pragma: no cover - exercised by runtime integrations
        logger.exception("Query pipeline failed unexpectedly.")
        raise HTTPException(
            status_code=503,
            detail="Query pipeline is currently unavailable.",
        ) from exc
