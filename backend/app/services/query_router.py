"""Agent 2 query routing over Supabase chunk metadata and embeddings."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import logging
import re
from typing import Any, Sequence

from app.db.supabase_adapter import SupabaseChunkAdapter
from app.models.schemas import DocType
from app.models.vector_store import ChunkMatch, ChunkRecord
from app.services.embeddings import SentenceTransformerEmbeddingService

logger = logging.getLogger(__name__)
ALIGNMENT_STOPWORDS = {
    "a",
    "about",
    "against",
    "and",
    "as",
    "at",
    "by",
    "compare",
    "comparison",
    "criterion",
    "document",
    "evidence",
    "find",
    "flaw",
    "flaws",
    "for",
    "from",
    "gap",
    "gaps",
    "in",
    "is",
    "naac",
    "of",
    "on",
    "or",
    "question",
    "requirement",
    "section",
    "show",
    "tell",
    "the",
    "this",
    "to",
    "what",
    "with",
}


@dataclass(frozen=True)
class RoutedChunk:
    """Normalized routed chunk used by Agent 3 and the API layer."""

    doc_type: DocType
    content: str
    section_header: str
    metadata: dict[str, Any]
    distance: float


@dataclass(frozen=True)
class RoutedQuery:
    """Result of Agent 2 routing for one natural-language query."""

    original_query: str
    section_header: str
    requirement_section_header: str
    evidence_section_header: str
    requirement_matches: list[RoutedChunk]
    evidence_matches: list[RoutedChunk]
    alignment_strategy: str
    confidence_score: float


@dataclass(frozen=True)
class SectionAlignmentDecision:
    """Resolved section pairing between requirement and evidence documents."""

    section_header: str
    requirement_section_header: str
    evidence_section_header: str
    alignment_strategy: str


class AgentTwoQueryRouter:
    """Embed a user query and map it to the most relevant stored sections."""

    def __init__(
        self,
        *,
        embedding_service: SentenceTransformerEmbeddingService,
        chunk_adapter: SupabaseChunkAdapter,
        retrieval_limit: int = 4,
    ) -> None:
        self.embedding_service = embedding_service
        self.chunk_adapter = chunk_adapter
        self.retrieval_limit = retrieval_limit

    def route_query(self, query: str) -> RoutedQuery:
        """Retrieve requirement and evidence chunks for the given query."""
        normalized_query = normalize_text(query)

        if not normalized_query:
            raise ValueError("Query cannot be empty.")

        logger.info("Agent 2 routing started for query: %s", normalized_query[:120])
        query_embedding = self.embedding_service.embed_text(normalized_query)
        requirement_matches = self._normalize_matches(
            self.chunk_adapter.similarity_search(
                query_embedding,
                doc_type=DocType.NAAC_REQUIREMENT,
                limit=max(self.retrieval_limit * 2, 6),
            )
        )
        evidence_matches = self._normalize_matches(
            self.chunk_adapter.similarity_search(
                query_embedding,
                doc_type=DocType.MVSR_EVIDENCE,
                limit=max(self.retrieval_limit * 2, 6),
            )
        )
        requirement_library = self._build_section_library(DocType.NAAC_REQUIREMENT)
        evidence_library = self._build_section_library(DocType.MVSR_EVIDENCE)

        alignment = self._resolve_section_alignment(
            normalized_query,
            requirement_matches=requirement_matches,
            evidence_matches=evidence_matches,
            requirement_library=requirement_library,
            evidence_library=evidence_library,
        )
        requirement_matches = self._load_section_matches(
            doc_type=DocType.NAAC_REQUIREMENT,
            query_embedding=query_embedding,
            preferred_matches=requirement_matches,
            fallback_library=requirement_library,
            section_header=alignment.requirement_section_header,
        )
        evidence_matches = self._load_section_matches(
            doc_type=DocType.MVSR_EVIDENCE,
            query_embedding=query_embedding,
            preferred_matches=evidence_matches,
            fallback_library=evidence_library,
            section_header=alignment.evidence_section_header,
        )

        routed_query = RoutedQuery(
            original_query=normalized_query,
            section_header=alignment.section_header,
            requirement_section_header=alignment.requirement_section_header,
            evidence_section_header=alignment.evidence_section_header,
            requirement_matches=requirement_matches,
            evidence_matches=evidence_matches,
            alignment_strategy=alignment.alignment_strategy,
            confidence_score=self._estimate_confidence(requirement_matches, evidence_matches),
        )
        logger.info(
            "Agent 2 resolved query label '%s' to requirement '%s', evidence '%s' using '%s' "
            "with %s requirement matches and %s evidence matches (confidence %.2f).",
            routed_query.section_header,
            routed_query.requirement_section_header,
            routed_query.evidence_section_header,
            routed_query.alignment_strategy,
            len(routed_query.requirement_matches),
            len(routed_query.evidence_matches),
            routed_query.confidence_score,
        )
        return routed_query

    def _normalize_matches(self, matches: Sequence[ChunkMatch]) -> list[RoutedChunk]:
        """Convert vector-store matches into route-friendly chunk objects."""
        normalized: list[RoutedChunk] = []

        for match in matches:
            section_header = str(match.metadata.get("section_header", "")).strip() or "General"
            normalized.append(
                RoutedChunk(
                    doc_type=match.doc_type,
                    content=normalize_text(match.content),
                    section_header=section_header,
                    metadata=dict(match.metadata),
                    distance=float(match.distance),
                )
            )

        return normalized

    def _build_section_library(self, doc_type: DocType) -> list[RoutedChunk]:
        """Load one representative chunk per stored section header."""
        records = self.chunk_adapter.fetch_chunks(doc_type=doc_type, limit=250)
        grouped: dict[str, list[ChunkRecord]] = defaultdict(list)

        for record in records:
            section_header = str(record.metadata.get("section_header", "")).strip() or "General"
            grouped[section_header].append(record)

        section_library: list[RoutedChunk] = []
        for section_header, grouped_records in grouped.items():
            joined_content = " ".join(
                normalize_text(record.content) for record in grouped_records[:3] if record.content
            ).strip()
            metadata = dict(grouped_records[0].metadata)
            metadata["section_header"] = section_header
            section_library.append(
                RoutedChunk(
                    doc_type=doc_type,
                    content=joined_content,
                    section_header=section_header,
                    metadata=metadata,
                    distance=0.55,
                )
            )

        return section_library

    def _resolve_section_alignment(
        self,
        query: str,
        *,
        requirement_matches: Sequence[RoutedChunk],
        evidence_matches: Sequence[RoutedChunk],
        requirement_library: Sequence[RoutedChunk],
        evidence_library: Sequence[RoutedChunk],
    ) -> SectionAlignmentDecision:
        """Select the best requirement/evidence section pair for one query."""
        all_matches = [*requirement_matches, *evidence_matches]
        numeric_markers = extract_numeric_section_markers(query)
        primary_marker = numeric_markers[0] if numeric_markers else None

        if not all_matches and not requirement_library and not evidence_library:
            return SectionAlignmentDecision(
                section_header="Unmapped Query",
                requirement_section_header="Unmapped Query",
                evidence_section_header="Unmapped Query",
                alignment_strategy="no_matches",
            )

        if primary_marker:
            marker_alignment = self._resolve_marker_alignment(
                query=query,
                marker=primary_marker,
                requirement_matches=requirement_matches,
                evidence_matches=evidence_matches,
                requirement_library=requirement_library,
                evidence_library=evidence_library,
            )
            if marker_alignment is not None:
                return marker_alignment

        fallback_header = self._resolve_shared_header(requirement_matches, evidence_matches)
        return SectionAlignmentDecision(
            section_header=fallback_header,
            requirement_section_header=self._select_header_or_fallback(
                fallback_header,
                requirement_matches,
                requirement_library,
            ),
            evidence_section_header=self._select_header_or_fallback(
                fallback_header,
                evidence_matches,
                evidence_library,
            ),
            alignment_strategy="shared_similarity_routing",
        )

    def _resolve_marker_alignment(
        self,
        *,
        query: str,
        marker: str,
        requirement_matches: Sequence[RoutedChunk],
        evidence_matches: Sequence[RoutedChunk],
        requirement_library: Sequence[RoutedChunk],
        evidence_library: Sequence[RoutedChunk],
    ) -> SectionAlignmentDecision | None:
        """Resolve section pairs when the user explicitly references a section number."""
        requirement_marker_candidate = self._pick_best_marker_candidate(
            query=query,
            marker=marker,
            candidates=[*requirement_matches, *requirement_library],
        )
        evidence_marker_candidate = self._pick_best_marker_candidate(
            query=query,
            marker=marker,
            candidates=[*evidence_matches, *evidence_library],
        )

        if not requirement_marker_candidate and not evidence_marker_candidate:
            return None

        if requirement_marker_candidate and evidence_marker_candidate:
            direct_similarity = section_similarity(
                requirement_marker_candidate,
                evidence_marker_candidate,
            )

            if direct_similarity >= 0.16:
                return SectionAlignmentDecision(
                    section_header=build_section_label(
                        marker,
                        requirement_marker_candidate.section_header,
                        evidence_marker_candidate.section_header,
                    ),
                    requirement_section_header=requirement_marker_candidate.section_header,
                    evidence_section_header=evidence_marker_candidate.section_header,
                    alignment_strategy="explicit_marker_match",
                )

            alternative_requirement = self._align_to_anchor(
                query=query,
                anchor=evidence_marker_candidate,
                candidates=requirement_library,
                preferred_marker=marker,
            )
            if alternative_requirement and section_similarity(
                alternative_requirement,
                evidence_marker_candidate,
            ) > direct_similarity + 0.08:
                logger.info(
                    "Agent 2 detected header drift for marker '%s' and re-aligned requirement "
                    "section '%s' to evidence section '%s'.",
                    marker,
                    alternative_requirement.section_header,
                    evidence_marker_candidate.section_header,
                )
                return SectionAlignmentDecision(
                    section_header=build_section_label(
                        marker,
                        alternative_requirement.section_header,
                        evidence_marker_candidate.section_header,
                    ),
                    requirement_section_header=alternative_requirement.section_header,
                    evidence_section_header=evidence_marker_candidate.section_header,
                    alignment_strategy="semantic_alignment_from_evidence",
                )

            alternative_evidence = self._align_to_anchor(
                query=query,
                anchor=requirement_marker_candidate,
                candidates=evidence_library,
                preferred_marker=marker,
            )
            if alternative_evidence and section_similarity(
                requirement_marker_candidate,
                alternative_evidence,
            ) > direct_similarity + 0.08:
                logger.info(
                    "Agent 2 detected header drift for marker '%s' and re-aligned evidence "
                    "section '%s' to requirement section '%s'.",
                    marker,
                    alternative_evidence.section_header,
                    requirement_marker_candidate.section_header,
                )
                return SectionAlignmentDecision(
                    section_header=build_section_label(
                        marker,
                        requirement_marker_candidate.section_header,
                        alternative_evidence.section_header,
                    ),
                    requirement_section_header=requirement_marker_candidate.section_header,
                    evidence_section_header=alternative_evidence.section_header,
                    alignment_strategy="semantic_alignment_from_requirement",
                )

            return SectionAlignmentDecision(
                section_header=build_section_label(
                    marker,
                    requirement_marker_candidate.section_header,
                    evidence_marker_candidate.section_header,
                ),
                requirement_section_header=requirement_marker_candidate.section_header,
                evidence_section_header=evidence_marker_candidate.section_header,
                alignment_strategy="explicit_marker_match_low_similarity",
            )

        anchor = evidence_marker_candidate or requirement_marker_candidate
        opposite_library = requirement_library if evidence_marker_candidate else evidence_library
        aligned_counterpart = self._align_to_anchor(
            query=query,
            anchor=anchor,
            candidates=opposite_library,
            preferred_marker=marker,
        )

        if evidence_marker_candidate:
            requirement_header = (
                aligned_counterpart.section_header
                if aligned_counterpart is not None
                else evidence_marker_candidate.section_header
            )
            return SectionAlignmentDecision(
                section_header=build_section_label(
                    marker,
                    requirement_header,
                    evidence_marker_candidate.section_header,
                ),
                requirement_section_header=requirement_header,
                evidence_section_header=evidence_marker_candidate.section_header,
                alignment_strategy="semantic_alignment_from_evidence",
            )

        evidence_header = (
            aligned_counterpart.section_header
            if aligned_counterpart is not None
            else requirement_marker_candidate.section_header
        )
        return SectionAlignmentDecision(
            section_header=build_section_label(
                marker,
                requirement_marker_candidate.section_header,
                evidence_header,
            ),
            requirement_section_header=requirement_marker_candidate.section_header,
            evidence_section_header=evidence_header,
            alignment_strategy="semantic_alignment_from_requirement",
        )

    def _resolve_shared_header(
        self,
        requirement_matches: Sequence[RoutedChunk],
        evidence_matches: Sequence[RoutedChunk],
    ) -> str:
        """Select the most likely shared section header without explicit markers."""
        all_matches = [*requirement_matches, *evidence_matches]

        if not all_matches:
            return "Unmapped Query"

        header_scores: dict[str, float] = defaultdict(float)
        for match in all_matches:
            normalized_header = normalize_header_key(match.section_header)
            header_scores[normalized_header] += max(0.0, 1.25 - match.distance)

        best_header_key = max(header_scores, key=header_scores.get)

        for match in all_matches:
            if normalize_header_key(match.section_header) == best_header_key:
                return match.section_header

        return all_matches[0].section_header

    def _select_header_or_fallback(
        self,
        target_header: str,
        matches: Sequence[RoutedChunk],
        library: Sequence[RoutedChunk],
    ) -> str:
        """Return an exact matching header if available, else a sensible fallback."""
        normalized_target = normalize_header_key(target_header)

        for candidate in [*matches, *library]:
            if normalize_header_key(candidate.section_header) == normalized_target:
                return candidate.section_header

        if matches:
            return matches[0].section_header
        if library:
            return library[0].section_header
        return target_header

    def _pick_best_marker_candidate(
        self,
        *,
        query: str,
        marker: str,
        candidates: Sequence[RoutedChunk],
    ) -> RoutedChunk | None:
        """Choose the best candidate section for an explicitly requested marker."""
        ranked_candidates = self._deduplicate_candidates(candidates)
        matching_candidates = [
            candidate
            for candidate in ranked_candidates
            if header_matches_marker(candidate.section_header, marker)
        ]

        if not matching_candidates:
            return None

        return max(
            matching_candidates,
            key=lambda candidate: score_candidate_for_query(candidate, query, marker=marker),
        )

    def _align_to_anchor(
        self,
        *,
        query: str,
        anchor: RoutedChunk | None,
        candidates: Sequence[RoutedChunk],
        preferred_marker: str | None,
    ) -> RoutedChunk | None:
        """Select the best semantic counterpart to one anchor section."""
        if anchor is None:
            return None

        ranked_candidates = self._deduplicate_candidates(candidates)
        if not ranked_candidates:
            return None

        return max(
            ranked_candidates,
            key=lambda candidate: score_alignment_candidate(
                candidate=candidate,
                anchor=anchor,
                query=query,
                preferred_marker=preferred_marker,
            ),
        )

    def _deduplicate_candidates(self, candidates: Sequence[RoutedChunk]) -> list[RoutedChunk]:
        """Prefer the closest candidate for each unique section header."""
        deduplicated: dict[str, RoutedChunk] = {}

        for candidate in candidates:
            key = normalize_header_key(candidate.section_header)
            existing = deduplicated.get(key)
            if existing is None or candidate.distance < existing.distance:
                deduplicated[key] = candidate

        return list(deduplicated.values())

    def _load_section_matches(
        self,
        *,
        doc_type: DocType,
        query_embedding: Sequence[float],
        preferred_matches: Sequence[RoutedChunk],
        fallback_library: Sequence[RoutedChunk],
        section_header: str,
    ) -> list[RoutedChunk]:
        """Load top chunks for the resolved section, falling back gracefully."""
        normalized_target = normalize_header_key(section_header)

        if normalized_target and normalized_target != "unmapped query":
            resolved_matches = self._normalize_matches(
                self.chunk_adapter.similarity_search(
                    query_embedding,
                    doc_type=doc_type,
                    section_header=section_header,
                    limit=self.retrieval_limit,
                )
            )
            if resolved_matches:
                return resolved_matches

            fetched_records = self.chunk_adapter.fetch_chunks(
                doc_type=doc_type,
                section_header=section_header,
                limit=self.retrieval_limit,
            )
            normalized_records = self._normalize_records(fetched_records)
            if normalized_records:
                return normalized_records[: self.retrieval_limit]

        filtered_preferred = [
            match
            for match in preferred_matches
            if normalize_header_key(match.section_header) == normalized_target
        ]
        if filtered_preferred:
            return list(filtered_preferred[: self.retrieval_limit])

        if preferred_matches:
            return list(preferred_matches[: self.retrieval_limit])
        if fallback_library:
            return list(fallback_library[: self.retrieval_limit])
        return []

    def _normalize_records(self, records: Sequence[ChunkRecord]) -> list[RoutedChunk]:
        """Convert plain fetch records into RoutedChunk objects."""
        normalized: list[RoutedChunk] = []
        for record in records:
            section_header = str(record.metadata.get("section_header", "")).strip() or "General"
            normalized.append(
                RoutedChunk(
                    doc_type=record.doc_type,
                    content=normalize_text(record.content),
                    section_header=section_header,
                    metadata=dict(record.metadata),
                    distance=0.55,
                )
            )
        return normalized

    def _estimate_confidence(
        self,
        requirement_matches: Sequence[RoutedChunk],
        evidence_matches: Sequence[RoutedChunk],
    ) -> float:
        """Estimate confidence from the best requirement and evidence distances."""
        if not requirement_matches and not evidence_matches:
            return 0.0

        top_distances = [
            match.distance
            for match in [*requirement_matches[:1], *evidence_matches[:1]]
        ]
        average_distance = sum(top_distances) / len(top_distances)
        confidence = max(0.05, min(0.98, 1.0 - average_distance))
        return round(confidence, 2)


def normalize_text(value: str) -> str:
    """Collapse noisy whitespace into a readable string."""
    return re.sub(r"\s+", " ", value).strip()


def normalize_header_key(value: str) -> str:
    """Normalize a section header for matching purposes."""
    return normalize_text(value).lower()


def extract_numeric_section_markers(query: str) -> list[str]:
    """Extract ordered numeric markers like 3 or 3.2 from a query."""
    lowered = query.lower()
    ordered_markers: list[str] = []

    for match in re.finditer(r"(section|criterion)\s+([0-9]+(?:\.[0-9]+)?)", lowered):
        marker = match.group(2)
        if marker not in ordered_markers:
            ordered_markers.append(marker)

    return ordered_markers


def extract_section_markers(query: str) -> list[str]:
    """Extract section/criterion markers like '3', '3.2', or 'criterion 2'."""
    lowered = query.lower()
    markers: list[str] = []

    for match in re.finditer(r"(section|criterion)\s+([0-9]+(?:\.[0-9]+)?)", lowered):
        numeric_marker = match.group(2)
        prefixed_marker = f"{match.group(1)} {match.group(2)}"
        if numeric_marker not in markers:
            markers.append(numeric_marker)
        if prefixed_marker not in markers:
            markers.append(prefixed_marker)

    return markers


def build_section_label(
    marker: str | None,
    requirement_header: str,
    evidence_header: str,
) -> str:
    """Return a readable section label for the routed query."""
    if marker:
        return f"Section {marker}"
    if normalize_header_key(requirement_header) == normalize_header_key(evidence_header):
        return requirement_header
    return evidence_header or requirement_header


def extract_section_prefix(header: str) -> str | None:
    """Extract a leading numeric section prefix from a header."""
    match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)*)", header)
    if not match:
        return None
    return match.group(1)


def header_matches_marker(header: str, marker: str) -> bool:
    """Return whether a section header aligns with a requested numeric marker."""
    prefix = extract_section_prefix(header)
    if prefix is None:
        normalized_header = normalize_header_key(header)
        return marker in normalized_header

    return prefix == marker or prefix.startswith(f"{marker}.")


def tokenize_alignment_text(value: str) -> set[str]:
    """Tokenize text into coarse semantic tokens for section alignment."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", normalize_header_key(value))
    tokens = {
        token
        for token in cleaned.split()
        if len(token) > 2 and token not in ALIGNMENT_STOPWORDS and not token.isdigit()
    }
    return tokens


def token_overlap_score(left: str, right: str) -> float:
    """Return a simple overlap score between two texts."""
    left_tokens = tokenize_alignment_text(left)
    right_tokens = tokenize_alignment_text(right)

    if not left_tokens or not right_tokens:
        return 0.0

    intersection_size = len(left_tokens & right_tokens)
    if intersection_size == 0:
        return 0.0

    return intersection_size / min(len(left_tokens), len(right_tokens))


def score_candidate_for_query(
    candidate: RoutedChunk,
    query: str,
    *,
    marker: str | None,
) -> float:
    """Score how well one candidate aligns to the user's query."""
    score = max(0.0, 1.25 - candidate.distance)
    score += token_overlap_score(candidate.section_header, query) * 1.15
    score += token_overlap_score(candidate.content, query) * 0.45

    if marker and header_matches_marker(candidate.section_header, marker):
        score += 1.35
        if extract_section_prefix(candidate.section_header) == marker:
            score += 0.45

    return score


def section_similarity(left: RoutedChunk, right: RoutedChunk) -> float:
    """Estimate whether two section candidates discuss the same topic."""
    header_similarity = token_overlap_score(left.section_header, right.section_header)
    content_similarity = token_overlap_score(left.content, right.content)
    cross_similarity = token_overlap_score(
        f"{left.section_header} {left.content}",
        f"{right.section_header} {right.content}",
    )
    return round((header_similarity * 0.4) + (content_similarity * 0.2) + (cross_similarity * 0.4), 4)


def score_alignment_candidate(
    *,
    candidate: RoutedChunk,
    anchor: RoutedChunk,
    query: str,
    preferred_marker: str | None,
) -> float:
    """Score a candidate section against an anchor from the opposite document."""
    score = section_similarity(candidate, anchor) * 2.4
    score += token_overlap_score(candidate.section_header, query) * 0.5
    score += token_overlap_score(candidate.content, query) * 0.25
    score += max(0.0, 1.0 - candidate.distance) * 0.15

    if preferred_marker and header_matches_marker(candidate.section_header, preferred_marker):
        score += 0.18

    return score
