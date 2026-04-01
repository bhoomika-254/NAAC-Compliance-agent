import unittest
from io import BytesIO

from fastapi.testclient import TestClient

from app.dependencies import (
    get_agent_one_ingestion_service_factory,
    get_compliance_query_service_factory,
    get_health_service_factory,
    get_ingest_job_store,
)
from app.main import app
from app.models.schemas import ComplianceStatus, HealthResponse, QueryResponse
from app.services.ingest_jobs import IngestJobStore


class FakeIngestionService:
    def ingest_document(self, *, file_name, file_bytes, doc_type, progress_callback=None):
        from app.models.schemas import IngestResponse, SectionSummary

        return IngestResponse(
            status="success",
            message=f"Processed {file_name}",
            doc_type=doc_type,
            total_sections=1,
            sections=[
                SectionSummary(
                    section_header="Document Overview",
                    content_preview="Preview",
                    page_range="1",
                    word_count=5,
                )
            ],
        )


class FakeQueryService:
    def answer_query(self, query):
        return QueryResponse(
            naac_requirement=f"Requirement for {query}",
            mvsr_evidence=f"Evidence for {query}",
            compliance_analysis="Structured Phase 5 comparison.",
            recommendations=["Close the evidence gap."],
            status=ComplianceStatus.PARTIALLY_COMPLIANT,
            section_header="3.2 Research",
            confidence_score=0.78,
        )


class FakeHealthService:
    def get_health_snapshot(self):
        return HealthResponse(
            status="ok",
            total_chunks=24,
            naac_chunks=10,
            mvsr_chunks=14,
            database_reachable=True,
            database_message="ready",
            ingestion_pipeline_ready=True,
            query_pipeline_ready=True,
            llm_model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        )


class PhaseOneApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_root_endpoint_exposes_service_metadata(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["service"], "NAAC Compliance Intelligence System")

    def test_health_endpoint_returns_placeholder_stats(self):
        app.dependency_overrides[get_health_service_factory] = lambda: (lambda: FakeHealthService())
        try:
            response = self.client.get("/api/health")
            payload = response.json()
        finally:
            app.dependency_overrides.clear()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["database_reachable"])
        self.assertIn("llm_model", payload)
        self.assertIn("embedding_model", payload)

    def test_query_endpoint_rejects_blank_queries(self):
        response = self.client.post("/api/query", json={"query": "   "})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Query cannot be empty.")

    def test_query_endpoint_returns_structured_payload(self):
        app.dependency_overrides[get_compliance_query_service_factory] = lambda: (lambda: FakeQueryService())
        try:
            response = self.client.post("/api/query", json={"query": "compare section 3"})
            payload = response.json()
        finally:
            app.dependency_overrides.clear()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["status"], "partially_compliant")
        self.assertEqual(payload["section_header"], "3.2 Research")
        self.assertIn("Requirement for compare section 3", payload["naac_requirement"])

    def test_ingest_endpoint_rejects_non_pdf_filenames(self):
        app.dependency_overrides[get_agent_one_ingestion_service_factory] = lambda: (
            lambda: (_ for _ in ()).throw(RuntimeError("Service factory should not be called"))
        )
        app.dependency_overrides[get_ingest_job_store] = lambda: IngestJobStore()
        upload = BytesIO(b"not-a-pdf")
        try:
            response = self.client.post(
                "/api/ingest",
                files={"file": ("sample.txt", upload, "text/plain")},
                data={"doc_type": "naac_requirement"},
            )
        finally:
            app.dependency_overrides.clear()

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Only PDF files are accepted.")

    def test_ingest_endpoint_accepts_pdf_upload_placeholder(self):
        job_store = IngestJobStore()
        app.dependency_overrides[get_agent_one_ingestion_service_factory] = lambda: FakeIngestionService
        app.dependency_overrides[get_ingest_job_store] = lambda: job_store
        upload = BytesIO(b"%PDF-1.4\n%%EOF")
        try:
            response = self.client.post(
                "/api/ingest",
                files={"file": ("sample.pdf", upload, "application/pdf")},
                data={"doc_type": "naac_requirement"},
            )
            payload = response.json()
        finally:
            app.dependency_overrides.clear()

        self.assertEqual(response.status_code, 202)
        self.assertEqual(payload["doc_type"], "naac_requirement")
        self.assertEqual(payload["status"], "queued")
        self.assertIn("job_id", payload)

    def test_scheduler_endpoints_support_placeholder_job_lifecycle(self):
        create_response = self.client.post(
            "/api/scheduler/",
            json={
                "job_name": "Nightly sync",
                "cron_expression": "0 0 * * *",
                "enabled": True,
            },
        )
        created = create_response.json()

        self.assertEqual(create_response.status_code, 200)
        self.assertTrue(created["enabled"])

        list_response = self.client.get("/api/scheduler/")
        self.assertEqual(list_response.status_code, 200)
        self.assertEqual(len(list_response.json()["jobs"]), 1)

        toggle_response = self.client.put(f"/api/scheduler/{created['job_id']}/toggle")
        self.assertEqual(toggle_response.status_code, 200)
        self.assertFalse(toggle_response.json()["enabled"])

        delete_response = self.client.delete(f"/api/scheduler/{created['job_id']}")
        self.assertEqual(delete_response.status_code, 200)
        self.assertEqual(delete_response.json()["status"], "deleted")


if __name__ == "__main__":
    unittest.main()
