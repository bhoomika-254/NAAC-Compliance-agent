import unittest

from fastapi.testclient import TestClient

from app.dependencies import get_health_service_factory, get_scheduler_service
from app.main import app
from app.models.schemas import HealthResponse, SchedulerJobRequest
from app.services.health import SystemHealthService
from app.services.scheduler import SchedulerService


class UnreachableAdapterFactory:
    def __call__(self):
        raise RuntimeError("database offline")


class ReadyHealthService:
    def get_health_snapshot(self):
        return HealthResponse(
            status="ok",
            total_chunks=9,
            naac_chunks=4,
            mvsr_chunks=5,
            database_reachable=True,
            database_message="reachable",
            ingestion_pipeline_ready=True,
            query_pipeline_ready=True,
            llm_model="meta-llama/Meta-Llama-3.1-8B-Instruct",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        )


class PhaseSixOperationTests(unittest.TestCase):
    def test_health_service_returns_degraded_snapshot_when_store_is_unreachable(self):
        from app.config import Settings

        service = SystemHealthService(
            settings=Settings(),
            chunk_adapter_factory=UnreachableAdapterFactory(),
        )

        snapshot = service.get_health_snapshot()

        self.assertEqual(snapshot.status, "degraded")
        self.assertFalse(snapshot.database_reachable)
        self.assertFalse(snapshot.ingestion_pipeline_ready)
        self.assertFalse(snapshot.query_pipeline_ready)

    def test_scheduler_service_validates_and_toggles_jobs(self):
        service = SchedulerService()
        created = service.create_job(
            SchedulerJobRequest(
                job_name="Nightly sweep",
                cron_expression="0 0 * * *",
                enabled=True,
                target_url="https://example.edu/feed",
            )
        )

        self.assertEqual(created.status, "scheduled")
        self.assertIsNotNone(created.next_run)
        self.assertEqual(created.target_url, "https://example.edu/feed")

        toggled = service.toggle_job(created.job_id)
        self.assertFalse(toggled.enabled)
        self.assertEqual(toggled.status, "paused")
        self.assertIsNone(toggled.next_run)

    def test_scheduler_route_rejects_invalid_cron_expression(self):
        app.dependency_overrides[get_scheduler_service] = lambda: SchedulerService()
        client = TestClient(app)

        try:
            response = client.post(
                "/api/scheduler/",
                json={
                    "job_name": "Broken job",
                    "cron_expression": "bad cron",
                    "enabled": True,
                },
            )
        finally:
            app.dependency_overrides.clear()

        self.assertEqual(response.status_code, 400)
        self.assertIn("Cron expression", response.json()["detail"])

    def test_scheduler_service_rejects_malformed_wildcard_expression(self):
        service = SchedulerService()

        with self.assertRaises(ValueError):
            service.create_job(
                SchedulerJobRequest(
                    job_name="Broken wildcard",
                    cron_expression="** ** ** ** **",
                    enabled=True,
                )
            )

    def test_health_route_uses_injected_service(self):
        app.dependency_overrides[get_health_service_factory] = lambda: (lambda: ReadyHealthService())
        client = TestClient(app)

        try:
            response = client.get("/api/health")
        finally:
            app.dependency_overrides.clear()

        payload = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["total_chunks"], 9)
        self.assertTrue(payload["query_pipeline_ready"])


if __name__ == "__main__":
    unittest.main()
