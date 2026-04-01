"""
NAAC Compliance Intelligence System FastAPI backend entry point.

This module wires together the route modules and configures CORS
for the React frontend.
"""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routes import health, ingest, query, scheduler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan startup and shutdown hooks."""
    settings = get_settings()
    print("=" * 60)
    print("  NAAC Compliance Intelligence System")
    print("=" * 60)
    print(f"  LLM Model      : {settings.llm_model_id}")
    print(f"  Embedding Model: {settings.embedding_model_id}")
    print(f"  Supabase Table : {settings.supabase_table}")
    print(f"  CORS Origins   : {settings.cors_origins}")
    print("=" * 60)
    yield
    print("Shutting down NAAC Compliance backend...")


app = FastAPI(
    title="NAAC Compliance Intelligence System",
    description=(
        "3-Agent LangChain backend for automated NAAC compliance analysis. "
        "Agent 1 ingests and chunks documents by semantic headings. "
        "Agent 2 routes queries to relevant sections. "
        "Agent 3 generates structured gap analysis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest.router)
app.include_router(query.router)
app.include_router(health.router)
app.include_router(scheduler.router)


@app.get("/")
async def root():
    """Root endpoint with basic service info."""
    return {
        "service": "NAAC Compliance Intelligence System",
        "version": "1.0.0",
        "docs": "/docs",
    }
