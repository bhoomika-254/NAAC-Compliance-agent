"""Operational health service for dashboard and verification surfaces."""

from __future__ import annotations

from datetime import datetime
import logging
from typing import Callable

from app.config import Settings
from app.models.schemas import DocType, HealthResponse

logger = logging.getLogger(__name__)


class SystemHealthService:
    """Build a health snapshot without crashing when dependencies are unavailable."""

    def __init__(self, *, settings: Settings, chunk_adapter_factory: Callable[[], object]) -> None:
        self.settings = settings
        self._chunk_adapter_factory = chunk_adapter_factory

    def get_health_snapshot(self) -> HealthResponse:
        """Return a best-effort health snapshot for the operations dashboard."""
        database_reachable = False
        database_message = "Supabase/Postgres has not been verified yet."
        total_chunks = 0
        naac_chunks = 0
        mvsr_chunks = 0

        try:
            adapter = self._chunk_adapter_factory()
            total_chunks = adapter.count_chunks()
            naac_chunks = adapter.count_chunks(doc_type=DocType.NAAC_REQUIREMENT)
            mvsr_chunks = adapter.count_chunks(doc_type=DocType.MVSR_EVIDENCE)
            database_reachable = True
            database_message = "Supabase/Postgres query store is reachable."
        except Exception as exc:  # pragma: no cover - exercised in runtime integrations
            logger.warning("Health snapshot could not reach Supabase/Postgres: %s", exc)
            database_message = (
                "Supabase/Postgres query store is unavailable. "
                "Check `SUPABASE_DB_URL` and database reachability."
            )

        has_hf_token = bool(
            self.settings.huggingface_api_token
            and self.settings.huggingface_api_token != "hf_placeholder"
        )
        ingestion_ready = database_reachable and has_hf_token
        query_ready = database_reachable and has_hf_token

        status = "ok" if database_reachable and ingestion_ready and query_ready else "degraded"

        return HealthResponse(
            status=status,
            total_chunks=total_chunks,
            naac_chunks=naac_chunks,
            mvsr_chunks=mvsr_chunks,
            database_reachable=database_reachable,
            database_message=database_message,
            ingestion_pipeline_ready=ingestion_ready,
            query_pipeline_ready=query_ready,
            llm_model=self.settings.llm_model_id,
            embedding_model=self.settings.embedding_model_id,
            timestamp=datetime.utcnow(),
        )
