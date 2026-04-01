import unittest

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.dependencies import get_compliance_query_service_factory
from app.main import app
from app.models.schemas import ComplianceStatus, DocType, QueryResponse
from app.models.vector_store import ChunkMatch, ChunkRecord
from app.services.query_generation import AgentThreeComplianceGenerator
from app.services.query_router import AgentTwoQueryRouter


class FakeEmbeddingService:
    def embed_text(self, text):
        self.last_text = text
        return [0.25] * 384


class FakeChunkAdapter:
    def __init__(self):
        self.records = {
            DocType.NAAC_REQUIREMENT: [
                ChunkRecord(
                    doc_type=DocType.NAAC_REQUIREMENT,
                    content="Criterion 3.2 requires research publication support.",
                    metadata={
                        "section_header": "3.2 Research Publications",
                        "source_filename": "naac.pdf",
                        "page_start": 11,
                        "page_end": 13,
                    },
                )
            ],
            DocType.MVSR_EVIDENCE: [
                ChunkRecord(
                    doc_type=DocType.MVSR_EVIDENCE,
                    content="The institution records publications but lacks indexed output trends.",
                    metadata={
                        "section_header": "3.2 Research Publications",
                        "source_filename": "evidence.pdf",
                        "page_start": 9,
                        "page_end": 10,
                    },
                )
            ],
        }

    def similarity_search(self, query_embedding, *, doc_type=None, section_header=None, limit=5):
        doc_type = DocType(doc_type)
        rows = [
            ChunkMatch(
                doc_type=record.doc_type,
                content=record.content,
                metadata=record.metadata,
                distance=0.12 if doc_type == DocType.NAAC_REQUIREMENT else 0.18,
            )
            for record in self.records[doc_type]
            if section_header is None or record.metadata["section_header"] == section_header
        ]
        return rows[:limit]

    def fetch_chunks(self, *, doc_type=None, section_header=None, limit=100):
        doc_type = DocType(doc_type)
        rows = [
            record
            for record in self.records[doc_type]
            if section_header is None or record.metadata["section_header"] == section_header
        ]
        return rows[:limit]


class DriftChunkAdapter:
    def __init__(self):
        self.records = {
            DocType.NAAC_REQUIREMENT: [
                ChunkRecord(
                    doc_type=DocType.NAAC_REQUIREMENT,
                    content=(
                        "Section 3 covers student support, mentoring, and progression metrics "
                        "for enrolled learners."
                    ),
                    metadata={"section_header": "3 Student Support"},
                ),
                ChunkRecord(
                    doc_type=DocType.NAAC_REQUIREMENT,
                    content=(
                        "Infrastructure and learning resources cover campus facilities, "
                        "classrooms, laboratories, and digital infrastructure."
                    ),
                    metadata={"section_header": "4 Infrastructure and Learning Resources"},
                ),
            ],
            DocType.MVSR_EVIDENCE: [
                ChunkRecord(
                    doc_type=DocType.MVSR_EVIDENCE,
                    content=(
                        "Section 3 documents campus infrastructure, laboratories, classrooms, "
                        "and shared facilities maintained by the college."
                    ),
                    metadata={"section_header": "3 College Infrastructure"},
                )
            ],
        }

    def similarity_search(self, query_embedding, *, doc_type=None, section_header=None, limit=5):
        doc_type = DocType(doc_type)
        rows = []
        for index, record in enumerate(self.records[doc_type]):
            if section_header is not None and record.metadata["section_header"] != section_header:
                continue
            rows.append(
                ChunkMatch(
                    doc_type=record.doc_type,
                    content=record.content,
                    metadata=record.metadata,
                    distance=0.15 + (index * 0.08),
                )
            )
        return rows[:limit]

    def fetch_chunks(self, *, doc_type=None, section_header=None, limit=100):
        doc_type = DocType(doc_type)
        rows = [
            record
            for record in self.records[doc_type]
            if section_header is None or record.metadata["section_header"] == section_header
        ]
        return rows[:limit]


class FakeRunnable:
    def invoke(self, input):
        self.last_input = input
        return (
            '{"naac_requirement":"Requirement summary",'
            '"mvsr_evidence":"Evidence summary",'
            '"compliance_analysis":"There is partial coverage with a publications gap.",'
            '"recommendations":["Track indexed publications annually","Attach policy evidence"],'
            '"status":"partially_compliant",'
            '"section_header":"3.2 Research Publications",'
            '"confidence_score":0.84}'
        )


class FakeQueryService:
    def answer_query(self, query):
        return QueryResponse(
            naac_requirement="Requirement",
            mvsr_evidence="Evidence",
            compliance_analysis="Analysis",
            recommendations=["Action"],
            status=ComplianceStatus.COMPLIANT,
            section_header="1.1 Curricular Planning",
            confidence_score=0.91,
        )


class ExplodingQueryService:
    def answer_query(self, query):
        raise RuntimeError("database offline")


class FailingFactory:
    def __call__(self):
        raise OperationalError("select 1", {}, Exception("connection refused"))


class FakeChunkAdapterMissingEvidence:
    def similarity_search(self, query_embedding, *, doc_type=None, section_header=None, limit=5):
        if DocType(doc_type) == DocType.NAAC_REQUIREMENT:
            return [
                ChunkMatch(
                    doc_type=DocType.NAAC_REQUIREMENT,
                    content="Criterion 3.2 requires research publication support.",
                    metadata={"section_header": "3.2 Research Publications"},
                    distance=0.12,
                )
            ]

        return []

    def fetch_chunks(self, *, doc_type=None, section_header=None, limit=100):
        if DocType(doc_type) == DocType.NAAC_REQUIREMENT:
            return [
                ChunkRecord(
                    doc_type=DocType.NAAC_REQUIREMENT,
                    content="Criterion 3.2 requires research publication support.",
                    metadata={"section_header": "3.2 Research Publications"},
                )
            ]

        return []


class PhaseFiveQueryTests(unittest.TestCase):
    def test_agent_two_routes_query_to_shared_section_header(self):
        router = AgentTwoQueryRouter(
            embedding_service=FakeEmbeddingService(),
            chunk_adapter=FakeChunkAdapter(),
            retrieval_limit=3,
        )

        routed = router.route_query("compare section 3.2 research publications")

        self.assertEqual(routed.section_header, "Section 3.2")
        self.assertEqual(routed.requirement_section_header, "3.2 Research Publications")
        self.assertEqual(routed.evidence_section_header, "3.2 Research Publications")
        self.assertEqual(len(routed.requirement_matches), 1)
        self.assertEqual(len(routed.evidence_matches), 1)
        self.assertEqual(routed.alignment_strategy, "explicit_marker_match")
        self.assertGreater(routed.confidence_score, 0.7)

    def test_agent_two_semantically_realigns_mismatched_section_numbering(self):
        router = AgentTwoQueryRouter(
            embedding_service=FakeEmbeddingService(),
            chunk_adapter=DriftChunkAdapter(),
            retrieval_limit=3,
        )

        routed = router.route_query("In section 3, what are the flaws?")

        self.assertEqual(routed.section_header, "Section 3")
        self.assertEqual(routed.evidence_section_header, "3 College Infrastructure")
        self.assertEqual(
            routed.requirement_section_header,
            "4 Infrastructure and Learning Resources",
        )
        self.assertEqual(routed.alignment_strategy, "semantic_alignment_from_evidence")

    def test_agent_three_generates_structured_query_response(self):
        fake_runnable = FakeRunnable()
        generator = AgentThreeComplianceGenerator(
            chat_model_factory=lambda: object(),
            chain_factory=lambda _llm: fake_runnable,
        )
        router = AgentTwoQueryRouter(
            embedding_service=FakeEmbeddingService(),
            chunk_adapter=FakeChunkAdapter(),
            retrieval_limit=3,
        )
        routed = router.route_query("compare section 3.2 research publications")

        response = generator.generate_response(
            query="compare section 3.2 research publications",
            routed_query=routed,
        )

        self.assertEqual(response.status, ComplianceStatus.PARTIALLY_COMPLIANT)
        self.assertEqual(response.section_header, "3.2 Research Publications")
        self.assertEqual(response.requirement_section_header, "3.2 Research Publications")
        self.assertEqual(response.evidence_section_header, "3.2 Research Publications")
        self.assertEqual(response.alignment_strategy, "explicit_marker_match")
        self.assertEqual(len(response.recommendations), 2)
        self.assertEqual(len(fake_runnable.last_input["context"]), 2)

    def test_query_route_uses_phase_five_service(self):
        client = TestClient(app)
        app.dependency_overrides[get_compliance_query_service_factory] = lambda: (
            lambda: FakeQueryService()
        )

        try:
            response = client.post("/api/query", json={"query": "compare section 1.1"})
        finally:
            app.dependency_overrides.clear()

        payload = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["status"], "compliant")
        self.assertEqual(payload["section_header"], "1.1 Curricular Planning")

    def test_query_route_returns_503_for_unexpected_pipeline_failure(self):
        client = TestClient(app)
        app.dependency_overrides[get_compliance_query_service_factory] = lambda: (
            lambda: ExplodingQueryService()
        )

        try:
            response = client.post("/api/query", json={"query": "compare section 1.1"})
        finally:
            app.dependency_overrides.clear()

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Query pipeline is currently unavailable.")

    def test_query_route_returns_actionable_503_for_database_failure(self):
        client = TestClient(app)
        app.dependency_overrides[get_compliance_query_service_factory] = lambda: FailingFactory()

        try:
            response = client.post("/api/query", json={"query": "compare section 1.1"})
        finally:
            app.dependency_overrides.clear()

        self.assertEqual(response.status_code, 503)
        self.assertIn("Supabase/Postgres query store is unavailable", response.json()["detail"])

    def test_agent_three_returns_insufficient_evidence_when_one_side_is_missing(self):
        generator = AgentThreeComplianceGenerator(
            chat_model_factory=lambda: (_ for _ in ()).throw(RuntimeError("LLM should not be used")),
        )
        routed = AgentTwoQueryRouter(
            embedding_service=FakeEmbeddingService(),
            chunk_adapter=FakeChunkAdapterMissingEvidence(),
            retrieval_limit=3,
        ).route_query("compare research")

        response = generator.generate_response(query="compare research", routed_query=routed)

        self.assertEqual(response.status, ComplianceStatus.INSUFFICIENT_EVIDENCE)
        self.assertEqual(response.requirement_section_header, "3.2 Research Publications")
        self.assertEqual(response.alignment_strategy, "shared_similarity_routing")
        self.assertIn("Ingest or retrieve institutional evidence", response.recommendations[0])


if __name__ == "__main__":
    unittest.main()
