"""Shared dependency factories for backend services."""

from functools import lru_cache

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from app.config import get_settings
from app.db.supabase_adapter import SupabaseChunkAdapter
from app.services.agent_one_llm import LlamaSectionExtractor
from app.services.embeddings import SentenceTransformerEmbeddingService
from app.services.health import SystemHealthService
from app.services.ingest_jobs import IngestJobStore
from app.services.ingestion import AgentOneIngestionService
from app.services.query_generation import AgentThreeComplianceGenerator, ComplianceQueryService
from app.services.query_router import AgentTwoQueryRouter
from app.services.scheduler import SchedulerService


@lru_cache()
def get_supabase_chunk_adapter() -> SupabaseChunkAdapter:
    """Return the shared Supabase chunk adapter for the configured table."""
    settings = get_settings()
    adapter = SupabaseChunkAdapter(
        db_url=settings.supabase_db_url,
        table_name=settings.supabase_table,
        embedding_dimension=settings.embedding_dimension,
    )
    adapter.ensure_store()
    return adapter


@lru_cache()
def get_embedding_service() -> SentenceTransformerEmbeddingService:
    """Return the shared embedding service for the configured model."""
    settings = get_settings()
    return SentenceTransformerEmbeddingService(
        model_name=settings.embedding_model_id,
        expected_dimension=settings.embedding_dimension,
    )


@lru_cache()
def get_agent_one_ingestion_service() -> AgentOneIngestionService:
    """Return the shared Agent 1 ingestion service."""
    settings = get_settings()
    return AgentOneIngestionService(
        embedding_service=get_embedding_service(),
        chunk_adapter=get_supabase_chunk_adapter(),
        section_extractor=get_agent_one_section_extractor(),
        sliding_window_pages=settings.sliding_window_pages,
        llm_model_id=settings.llm_model_id,
        max_retries=settings.max_retries,
        retry_wait_seconds=settings.retry_wait_seconds,
    )


@lru_cache()
def get_agent_one_section_extractor() -> LlamaSectionExtractor:
    """Return the shared Llama-backed Agent 1 section extractor."""
    settings = get_settings()
    return LlamaSectionExtractor(
        model_name=settings.llm_model_id,
        api_token=settings.huggingface_api_token,
        max_retries=settings.max_retries,
        retry_wait_seconds=settings.retry_wait_seconds,
        timeout_seconds=settings.llm_timeout_seconds,
    )


def get_agent_one_ingestion_service_factory():
    """Return a zero-argument factory so routes can validate input before init."""
    return get_agent_one_ingestion_service


@lru_cache()
def get_ingest_job_store() -> IngestJobStore:
    """Return the shared in-memory ingestion job store."""
    return IngestJobStore()


def build_huggingface_chat_model() -> ChatHuggingFace:
    """Build the shared Llama chat model used by Agent 3 when generation is needed."""
    settings = get_settings()

    if not settings.huggingface_api_token or settings.huggingface_api_token == "hf_placeholder":
        raise ValueError("HUGGINGFACE_API_TOKEN must be configured for Agent 3 generation.")

    endpoint = HuggingFaceEndpoint(
        repo_id=settings.llm_model_id,
        huggingfacehub_api_token=settings.huggingface_api_token,
        max_new_tokens=1100,
        temperature=0.2,
        top_p=0.9,
        timeout=settings.llm_timeout_seconds,
        task="text-generation",
        do_sample=False,
    )
    return ChatHuggingFace(
        llm=endpoint,
        model_id=settings.llm_model_id,
    )


@lru_cache()
def get_agent_two_query_router() -> AgentTwoQueryRouter:
    """Return the shared Agent 2 query router."""
    settings = get_settings()
    return AgentTwoQueryRouter(
        embedding_service=get_embedding_service(),
        chunk_adapter=get_supabase_chunk_adapter(),
        retrieval_limit=settings.query_retrieval_limit,
    )


@lru_cache()
def get_agent_three_generator() -> AgentThreeComplianceGenerator:
    """Return the shared Agent 3 compliance generator."""
    return AgentThreeComplianceGenerator(chat_model_factory=build_huggingface_chat_model)


@lru_cache()
def get_compliance_query_service() -> ComplianceQueryService:
    """Return the shared Phase 5 query orchestration service."""
    return ComplianceQueryService(
        router=get_agent_two_query_router(),
        generator=get_agent_three_generator(),
    )


def get_compliance_query_service_factory():
    """Return a zero-argument factory so routes can validate input before init."""
    return get_compliance_query_service


@lru_cache()
def get_health_service() -> SystemHealthService:
    """Return the shared operational health service."""
    return SystemHealthService(
        settings=get_settings(),
        chunk_adapter_factory=get_supabase_chunk_adapter,
    )


def get_health_service_factory():
    """Return a zero-argument factory so health checks can degrade gracefully."""
    return get_health_service


@lru_cache()
def get_scheduler_service() -> SchedulerService:
    """Return the shared in-memory scheduler service."""
    return SchedulerService()
