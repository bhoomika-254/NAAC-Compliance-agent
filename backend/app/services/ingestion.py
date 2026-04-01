"""
Agent 1 ingestion pipeline for PDF evidence processing.

This service extracts PDF text, asks the configured Llama model to segment each
sliding window into structured sections, stitches repeated headers across
windows, embeds the resulting sections, and stores them in public.chunks.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import io
import re
from typing import Callable, Protocol, Sequence

import pdfplumber
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_fixed

from app.db.supabase_adapter import SupabaseChunkAdapter
from app.models.schemas import DocType, IngestResponse, SectionSummary
from app.models.vector_store import ChunkInsert, ChunkMetadata
from app.services.agent_one_llm import ExtractedSection, LlamaSectionExtractor
from app.services.embeddings import SentenceTransformerEmbeddingService


class ProgressCallback(Protocol):
    """Callback used to stream backend progress into the job store."""

    def __call__(self, stage: str, message: str) -> None: ...


@dataclass
class AggregatedSection:
    """Mutable section accumulator for Agent 1 sliding-window aggregation."""

    section_header: str
    page_numbers: list[int] = field(default_factory=list)
    content_fragments: list[str] = field(default_factory=list)

    def add_content(self, content: str, page_numbers: Sequence[int]) -> None:
        """Append normalized content and track all associated pages."""
        normalized = normalize_whitespace(content)

        if not normalized:
            return

        for page_number in page_numbers:
            if page_number not in self.page_numbers:
                self.page_numbers.append(page_number)

        self.content_fragments.append(normalized)

    @property
    def content(self) -> str:
        """Return the stitched section content."""
        return "\n\n".join(fragment for fragment in self.content_fragments if fragment).strip()

    @property
    def page_range(self) -> str:
        """Return a compact page range string for UI summaries."""
        if not self.page_numbers:
            return ""

        start_page = min(self.page_numbers)
        end_page = max(self.page_numbers)

        if start_page == end_page:
            return str(start_page)

        return f"{start_page}-{end_page}"

    @property
    def word_count(self) -> int:
        """Return the section word count."""
        return len(self.content.split())


class AgentOneIngestionService:
    """LLM-backed continuous string aggregator for Phase 4 ingestion."""

    def __init__(
        self,
        *,
        embedding_service: SentenceTransformerEmbeddingService,
        chunk_adapter: SupabaseChunkAdapter,
        section_extractor: LlamaSectionExtractor,
        sliding_window_pages: int,
        llm_model_id: str,
        max_retries: int,
        retry_wait_seconds: int,
        pdf_text_extractor: Callable[[bytes], list[str]] | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.chunk_adapter = chunk_adapter
        self.section_extractor = section_extractor
        self.sliding_window_pages = sliding_window_pages
        self.llm_model_id = llm_model_id
        self.max_retries = max_retries
        self.retry_wait_seconds = retry_wait_seconds
        self._pdf_text_extractor = pdf_text_extractor or self._extract_pdf_pages

    def ingest_document(
        self,
        *,
        file_name: str,
        file_bytes: bytes,
        doc_type: DocType,
        progress_callback: ProgressCallback | None = None,
    ) -> IngestResponse:
        """Run the full Agent 1 ingestion pipeline for a single PDF."""
        if not file_bytes:
            raise ValueError("Uploaded PDF is empty.")

        self._report(progress_callback, "extracting_pdf", "Reading PDF pages.")
        page_texts = [normalize_whitespace(page_text) for page_text in self._pdf_text_extractor(file_bytes)]

        self._report(progress_callback, "llm_sectioning", "Agent 1 is analyzing section structure.")
        sections = self._aggregate_sections(page_texts, progress_callback)

        if not sections:
            raise ValueError("No readable sections were found in the uploaded PDF.")

        self._report(progress_callback, "embedding_sections", "Embedding stitched sections into 384-dimensional vectors.")
        chunk_payloads = self._build_chunk_payloads(
            sections=sections,
            file_name=file_name,
            doc_type=doc_type,
        )

        self._report(progress_callback, "storing_chunks", "Writing Agent 1 chunks to Supabase.")
        self._store_chunks(chunk_payloads)

        section_summaries = [self._build_section_summary(section) for section in sections]

        return IngestResponse(
            status="success",
            message=(
                f"Agent 1 aggregated {len(section_summaries)} stitched sections from "
                f"'{file_name}' and stored them in public.chunks."
            ),
            doc_type=doc_type,
            total_sections=len(section_summaries),
            sections=section_summaries,
        )

    def _extract_pdf_pages(self, file_bytes: bytes) -> list[str]:
        """Extract raw page text from the uploaded PDF bytes."""
        try:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                return [normalize_whitespace(page.extract_text() or "") for page in pdf.pages]
        except Exception as exc:  # pragma: no cover - exercised by runtime integrations
            raise ValueError("Unable to extract readable text from the uploaded PDF.") from exc

    def _aggregate_sections(
        self,
        page_texts: Sequence[str],
        progress_callback: ProgressCallback | None,
    ) -> list[AggregatedSection]:
        """Stitch sections across LLM-extracted sliding windows."""
        sections_by_key: "OrderedDict[str, AggregatedSection]" = OrderedDict()
        active_header = "Document Overview"

        for batch_start in range(0, len(page_texts), self.sliding_window_pages):
            batch = page_texts[batch_start : batch_start + self.sliding_window_pages]
            page_numbers = list(range(batch_start + 1, batch_start + len(batch) + 1))
            batch_text = self._build_window_text(batch, page_numbers)
            if batch_text is None:
                continue
            self._report(
                progress_callback,
                "llm_sectioning",
                f"Agent 1 is analyzing pages {page_numbers[0]}-{page_numbers[-1]}.",
            )
            extraction = self.section_extractor.extract_sections(
                window_text=batch_text,
                active_header=active_header,
            )

            for section in extraction.sections:
                self._merge_section(section, page_numbers, sections_by_key)

            active_header = extraction.carry_over_header or active_header

        self._report(progress_callback, "stitching_sections", "Stitching repeated section headers across windows.")
        return [section for section in sections_by_key.values() if section.content]

    def _build_window_text(self, batch: Sequence[str], page_numbers: Sequence[int]) -> str | None:
        """Build an LLM window prompt payload with explicit page markers."""
        windows = [
            f"[Page {page_number}]\n{page_text}"
            for page_number, page_text in zip(page_numbers, batch, strict=True)
            if page_text
        ]

        if not windows:
            return None

        return "\n\n".join(windows)

    def _merge_section(
        self,
        section: ExtractedSection,
        page_numbers: Sequence[int],
        sections_by_key: "OrderedDict[str, AggregatedSection]",
    ) -> None:
        """Merge one extracted section into the cross-window accumulator."""
        header = self._canonicalize_header(section.section_header)
        content = normalize_whitespace(section.content)

        if not header or not content:
            return

        key = self._normalize_header_key(header)

        if key not in sections_by_key:
            sections_by_key[key] = AggregatedSection(section_header=header)

        sections_by_key[key].add_content(content, page_numbers)

    def _build_chunk_payloads(
        self,
        *,
        sections: Sequence[AggregatedSection],
        file_name: str,
        doc_type: DocType,
    ) -> list[ChunkInsert]:
        """Convert aggregated sections into embedded chunk rows."""
        contents = [section.content for section in sections]
        embeddings = self.embedding_service.embed_texts(contents)
        chunk_payloads: list[ChunkInsert] = []

        for section, embedding in zip(sections, embeddings, strict=True):
            page_start = min(section.page_numbers) if section.page_numbers else None
            page_end = max(section.page_numbers) if section.page_numbers else None
            chunk_payloads.append(
                ChunkInsert(
                    doc_type=doc_type,
                    content=section.content,
                    metadata=ChunkMetadata(
                        section_header=section.section_header,
                        source_filename=file_name,
                        page_start=page_start,
                        page_end=page_end,
                        word_count=section.word_count,
                        agent="agent_1",
                        llm_model_id=self.llm_model_id,
                    ),
                    embedding=embedding,
                )
            )

        return chunk_payloads

    def _store_chunks(self, chunks: Sequence[ChunkInsert]) -> None:
        """Insert chunk payloads with retry protection around database writes."""
        retry_loop = Retrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_fixed(self.retry_wait_seconds),
            retry=retry_if_exception_type(Exception),
            reraise=True,
        )

        for attempt in retry_loop:
            with attempt:
                self.chunk_adapter.insert_chunks(chunks)

    def _build_section_summary(self, section: AggregatedSection) -> SectionSummary:
        """Convert an aggregated section into the API summary contract."""
        preview = section.content[:200].strip()
        if len(section.content) > 200:
            preview = f"{preview}..."

        return SectionSummary(
            section_header=section.section_header,
            content_preview=preview,
            page_range=section.page_range,
            word_count=section.word_count,
        )

    def _canonicalize_header(self, header: str) -> str:
        """Normalize heading text while preserving the visible title."""
        cleaned = normalize_whitespace(header)
        cleaned = re.sub(r"^[\-\u2022\s]+", "", cleaned)
        cleaned = cleaned.rstrip(":")
        return cleaned

    def _normalize_header_key(self, header: str) -> str:
        """Normalize section headers for repeated-header stitching."""
        return re.sub(r"\s+", " ", header.strip().lower())

    def _report(
        self,
        progress_callback: ProgressCallback | None,
        stage: str,
        message: str,
    ) -> None:
        """Send a stage update to the ingestion job tracker if present."""
        if progress_callback is not None:
            progress_callback(stage, message)


def normalize_whitespace(value: str) -> str:
    """Collapse noisy whitespace into a readable single-spaced string."""
    return re.sub(r"\s+", " ", value).strip()
