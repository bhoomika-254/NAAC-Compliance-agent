"""Agent 3 generation and Phase 5 query orchestration."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Protocol, Sequence

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

from app.models.schemas import ComplianceStatus, QueryResponse
from app.services.query_router import RoutedChunk, RoutedQuery

logger = logging.getLogger(__name__)


class RunnableLike(Protocol):
    """Minimal protocol for LangChain runnables used in tests and production."""

    def invoke(self, input: dict[str, Any]) -> Any: ...


class AgentThreeComplianceGenerator:
    """Generate structured NAAC gap analysis from routed chunks."""

    def __init__(
        self,
        *,
        chat_model_factory: Callable[[], Any],
        chain_factory: Callable[[Any], RunnableLike] | None = None,
    ) -> None:
        self._chat_model_factory = chat_model_factory
        self._chain_factory = chain_factory or self._create_chain
        self._chain: RunnableLike | None = None

    @property
    def chain(self) -> RunnableLike:
        """Lazily build the LangChain generation chain."""
        if self._chain is None:
            self._chain = self._chain_factory(self._chat_model_factory())
        return self._chain

    def generate_response(self, *, query: str, routed_query: RoutedQuery) -> QueryResponse:
        """Produce a structured QueryResponse from Agent 2 retrieval results."""
        requirement_text = join_match_content(routed_query.requirement_matches)
        evidence_text = join_match_content(routed_query.evidence_matches)

        if not routed_query.requirement_matches or not routed_query.evidence_matches:
            logger.warning(
                "Agent 3 skipped generation for section '%s' due to incomplete context "
                "(requirements=%s, evidence=%s).",
                routed_query.section_header,
                len(routed_query.requirement_matches),
                len(routed_query.evidence_matches),
            )
            return QueryResponse(
                naac_requirement=requirement_text,
                mvsr_evidence=evidence_text,
                compliance_analysis=(
                    "Insufficient cross-referenced material is available for a reliable "
                    "gap analysis. Ingest both requirement and evidence documents for this section."
                ),
                recommendations=build_missing_context_recommendations(routed_query),
                status=ComplianceStatus.INSUFFICIENT_EVIDENCE,
                section_header=routed_query.section_header,
                requirement_section_header=routed_query.requirement_section_header,
                evidence_section_header=routed_query.evidence_section_header,
                alignment_strategy=routed_query.alignment_strategy,
                confidence_score=min(routed_query.confidence_score, 0.35),
            )

        logger.info(
            "Agent 3 generating response for section '%s' using %s routed documents.",
            routed_query.section_header,
            len(routed_query.requirement_matches) + len(routed_query.evidence_matches),
        )
        raw_response = self.chain.invoke(
            {
                "question": query,
                "section_header": routed_query.section_header,
                "requirement_section_header": routed_query.requirement_section_header,
                "evidence_section_header": routed_query.evidence_section_header,
                "alignment_strategy": routed_query.alignment_strategy,
                "context": self._build_documents(routed_query),
            }
        )
        payload = self._parse_payload(raw_response)

        response = QueryResponse(
            naac_requirement=str(payload.get("naac_requirement") or requirement_text).strip(),
            mvsr_evidence=str(payload.get("mvsr_evidence") or evidence_text).strip(),
            compliance_analysis=str(payload.get("compliance_analysis") or "").strip(),
            recommendations=self._normalize_recommendations(payload.get("recommendations")),
            status=self._normalize_status(payload.get("status")),
            section_header=str(payload.get("section_header") or routed_query.section_header).strip(),
            requirement_section_header=routed_query.requirement_section_header,
            evidence_section_header=routed_query.evidence_section_header,
            alignment_strategy=routed_query.alignment_strategy,
            confidence_score=self._normalize_confidence(
                payload.get("confidence_score"),
                fallback=routed_query.confidence_score,
            ),
        )
        logger.info(
            "Agent 3 completed generation for section '%s' with status '%s'.",
            response.section_header,
            response.status.value,
        )
        return response

    def _create_chain(self, chat_model: Any) -> RunnableLike:
        """Create the Phase 5 LangChain stuff-documents chain."""
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "You are Agent 3 in a NAAC compliance intelligence system. "
                        "Use only the supplied context to compare NAAC requirements against "
                        "institutional evidence. Return valid JSON only with the keys "
                        "naac_requirement, mvsr_evidence, compliance_analysis, recommendations, "
                        "status, section_header, confidence_score. "
                        "Recommendations must be a JSON array of concise action items. "
                        "status must be one of: compliant, partially_compliant, non_compliant, insufficient_evidence."
                    ),
                ),
                (
                    "human",
                    (
                        "User question: {question}\n"
                        "Resolved query label: {section_header}\n"
                        "Requirement section: {requirement_section_header}\n"
                        "Evidence section: {evidence_section_header}\n"
                        "Alignment strategy: {alignment_strategy}\n\n"
                        "Context documents:\n{context}"
                    ),
                ),
            ]
        )
        document_prompt = PromptTemplate.from_template(
            "[doc_type={doc_type}] [section={section_header}] [source={source_filename}] "
            "[pages={page_start}-{page_end}]\n{page_content}"
        )
        return create_stuff_documents_chain(
            chat_model,
            prompt,
            document_prompt=document_prompt,
        )

    def _build_documents(self, routed_query: RoutedQuery) -> list[Document]:
        """Convert routed chunks into LangChain documents with metadata."""
        documents: list[Document] = []

        for match in [*routed_query.requirement_matches, *routed_query.evidence_matches]:
            documents.append(
                Document(
                    page_content=match.content,
                    metadata={
                        "doc_type": match.doc_type.value,
                        "section_header": match.section_header,
                        "source_filename": str(match.metadata.get("source_filename", "unknown")),
                        "page_start": str(match.metadata.get("page_start", "?")),
                        "page_end": str(match.metadata.get("page_end", "?")),
                    },
                )
            )

        return documents

    def _parse_payload(self, raw_response: Any) -> dict[str, Any]:
        """Parse the chain output into a JSON dictionary."""
        if hasattr(raw_response, "content"):
            content = str(raw_response.content)
        else:
            content = str(raw_response)

        extracted = extract_json_block(content)
        payload = json.loads(extracted)

        if not isinstance(payload, dict):
            raise ValueError("Agent 3 response must be a JSON object.")

        return payload

    def _normalize_status(self, status: Any) -> ComplianceStatus:
        """Normalize arbitrary status output into the enum contract."""
        normalized = str(status or "").strip().lower()

        if not normalized:
            return ComplianceStatus.INSUFFICIENT_EVIDENCE

        return ComplianceStatus(normalized)

    def _normalize_recommendations(self, raw_value: Any) -> list[str]:
        """Ensure recommendations are always a flat string list."""
        if isinstance(raw_value, list):
            return [str(item).strip() for item in raw_value if str(item).strip()]

        if isinstance(raw_value, str) and raw_value.strip():
            return [raw_value.strip()]

        return []

    def _normalize_confidence(self, raw_value: Any, *, fallback: float) -> float:
        """Clamp confidence to the API contract range."""
        try:
            normalized = float(raw_value)
        except (TypeError, ValueError):
            normalized = fallback

        return round(max(0.0, min(1.0, normalized)), 2)


class ComplianceQueryService:
    """Phase 5 orchestrator combining Agent 2 and Agent 3."""

    def __init__(
        self,
        *,
        router,
        generator: AgentThreeComplianceGenerator,
    ) -> None:
        self.router = router
        self.generator = generator

    def answer_query(self, query: str) -> QueryResponse:
        """Route a natural-language query and generate a structured response."""
        logger.info("Compliance query service orchestrating Agent 2 and Agent 3.")
        routed_query = self.router.route_query(query)
        return self.generator.generate_response(query=query, routed_query=routed_query)


def join_match_content(matches: Sequence[RoutedChunk]) -> str:
    """Join the top routed chunks into a readable response segment."""
    joined = "\n\n".join(match.content for match in matches[:2] if match.content)
    return joined.strip()


def build_missing_context_recommendations(routed_query: RoutedQuery) -> list[str]:
    """Return action items when the route lacks one side of the comparison."""
    recommendations: list[str] = []

    if not routed_query.requirement_matches:
        recommendations.append("Ingest the matching NAAC requirement document for this section.")

    if not routed_query.evidence_matches:
        recommendations.append("Ingest or retrieve institutional evidence aligned to this section.")

    recommendations.append("Re-run the query once both requirement and evidence chunks are available.")
    return recommendations


def extract_json_block(content: str) -> str:
    """Extract the first JSON object from an LLM string response."""
    start_index = content.find("{")
    end_index = content.rfind("}")

    if start_index == -1 or end_index == -1 or end_index <= start_index:
        raise ValueError("Agent 3 response did not contain valid JSON.")

    return content[start_index : end_index + 1]
