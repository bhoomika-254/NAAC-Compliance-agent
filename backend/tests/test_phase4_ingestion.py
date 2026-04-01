import unittest
from io import BytesIO
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.dependencies import (
    get_agent_one_ingestion_service_factory,
    get_ingest_job_store,
)
from app.main import app
from app.models.schemas import DocType, IngestResponse, SectionSummary
from app.services.agent_one_llm import LlamaSectionExtractor
from app.services.ingest_jobs import IngestJobStore
from app.services.ingestion import AgentOneIngestionService


class FakeEmbeddingService:
    def embed_texts(self, texts):
        return [[0.1] * 384 for _ in texts]


class RecordingChunkAdapter:
    def __init__(self):
        self.inserted_chunks = []

    def insert_chunks(self, chunks):
        self.inserted_chunks.extend(chunks)
        return len(chunks)


class FakeSectionExtractor:
    def __init__(self, window_results):
        self.window_results = list(window_results)

    def extract_sections(self, *, window_text, active_header):
        return self.window_results.pop(0)


class FakeRouteIngestionService:
    def ingest_document(self, *, file_name, file_bytes, doc_type, progress_callback=None):
        return IngestResponse(
            status="success",
            message=f"Processed {file_name}",
            doc_type=doc_type,
            total_sections=1,
            sections=[
                SectionSummary(
                    section_header="1.1 Curricular Planning",
                    content_preview="Preview",
                    page_range="1-2",
                    word_count=12,
                )
            ],
        )


class PhaseFourIngestionTests(unittest.TestCase):
    def test_llama_section_extractor_parses_json_content(self):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            '{"carry_over_header":"1.1 Curricular Planning",'
                            '"sections":[{"section_header":"1.1 Curricular Planning",'
                            '"content":"Curriculum design is documented."}]}'
                        )
                    )
                )
            ]
        )
        extractor = LlamaSectionExtractor(
            model_name="meta-llama/Meta-Llama-3.1-8B-Instruct",
            api_token="hf_test_token",
            max_retries=1,
            retry_wait_seconds=0,
            client_factory=lambda: SimpleNamespace(chat_completion=lambda **_: response),
            timeout_seconds=5,
        )

        result = extractor.extract_sections(
            window_text="[Page 1]\n1.1 Curricular Planning",
            active_header="Document Overview",
        )

        self.assertEqual(result.carry_over_header, "1.1 Curricular Planning")
        self.assertEqual(result.sections[0].section_header, "1.1 Curricular Planning")

    def test_agent_one_stitches_repeated_headers_across_batches(self):
        adapter = RecordingChunkAdapter()
        service = AgentOneIngestionService(
            embedding_service=FakeEmbeddingService(),
            chunk_adapter=adapter,
            section_extractor=FakeSectionExtractor(
                [
                    SimpleNamespace(
                        carry_over_header="1.1 Curricular Planning",
                        sections=[
                            SimpleNamespace(
                                section_header="1.1 Curricular Planning",
                                content="The institution outlines curriculum design.",
                            )
                        ],
                    ),
                    SimpleNamespace(
                        carry_over_header="2.1 Teaching Learning Process",
                        sections=[
                            SimpleNamespace(
                                section_header="1.1 Curricular Planning",
                                content="The curriculum is reviewed annually.",
                            ),
                            SimpleNamespace(
                                section_header="2.1 Teaching Learning Process",
                                content="Mentoring is active.",
                            ),
                        ],
                    ),
                    SimpleNamespace(
                        carry_over_header="1.1 Curricular Planning",
                        sections=[
                            SimpleNamespace(
                                section_header="1.1 Curricular Planning",
                                content="Board of studies feedback is documented.",
                            )
                        ],
                    ),
                ]
            ),
            sliding_window_pages=1,
            llm_model_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
            max_retries=1,
            retry_wait_seconds=0,
            pdf_text_extractor=lambda _bytes: [
                "1.1 Curricular Planning\nThe institution outlines curriculum design.",
                "The curriculum is reviewed annually.\n2.1 Teaching Learning Process\nMentoring is active.",
                "1.1 Curricular Planning\nBoard of studies feedback is documented.",
            ],
        )

        response = service.ingest_document(
            file_name="phase4.pdf",
            file_bytes=b"pdf",
            doc_type=DocType.NAAC_REQUIREMENT,
        )

        self.assertEqual(response.total_sections, 2)
        self.assertEqual(response.sections[0].section_header, "1.1 Curricular Planning")
        self.assertEqual(response.sections[0].page_range, "1-3")
        self.assertGreater(response.sections[0].word_count, 5)
        self.assertEqual(len(adapter.inserted_chunks), 2)

    def test_agent_one_rejects_documents_without_readable_sections(self):
        service = AgentOneIngestionService(
            embedding_service=FakeEmbeddingService(),
            chunk_adapter=RecordingChunkAdapter(),
            section_extractor=FakeSectionExtractor([]),
            sliding_window_pages=2,
            llm_model_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
            max_retries=1,
            retry_wait_seconds=0,
            pdf_text_extractor=lambda _bytes: ["", "   "],
        )

        with self.assertRaises(ValueError):
            service.ingest_document(
                file_name="empty.pdf",
                file_bytes=b"pdf",
                doc_type=DocType.MVSR_EVIDENCE,
            )

    def test_agent_one_skips_blank_windows_when_other_sections_exist(self):
        adapter = RecordingChunkAdapter()
        service = AgentOneIngestionService(
            embedding_service=FakeEmbeddingService(),
            chunk_adapter=adapter,
            section_extractor=FakeSectionExtractor(
                [
                    SimpleNamespace(
                        carry_over_header="1.1 Curricular Planning",
                        sections=[
                            SimpleNamespace(
                                section_header="1.1 Curricular Planning",
                                content="Structured curriculum evidence is present.",
                            )
                        ],
                    )
                ]
            ),
            sliding_window_pages=1,
            llm_model_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
            max_retries=1,
            retry_wait_seconds=0,
            pdf_text_extractor=lambda _bytes: [
                "",
                "1.1 Curricular Planning\nStructured curriculum evidence is present.",
            ],
        )

        response = service.ingest_document(
            file_name="mixed.pdf",
            file_bytes=b"pdf",
            doc_type=DocType.NAAC_REQUIREMENT,
        )

        self.assertEqual(response.total_sections, 1)
        self.assertEqual(adapter.inserted_chunks[0].metadata.page_start, 2)
        self.assertEqual(adapter.inserted_chunks[0].metadata.page_end, 2)

    def test_ingest_route_uses_injected_service(self):
        job_store = IngestJobStore()
        app.dependency_overrides[get_agent_one_ingestion_service_factory] = lambda: FakeRouteIngestionService
        app.dependency_overrides[get_ingest_job_store] = lambda: job_store
        client = TestClient(app)

        try:
            create_response = client.post(
                "/api/ingest",
                files={"file": ("sample.pdf", BytesIO(b"%PDF-1.4\n%%EOF"), "application/pdf")},
                data={"doc_type": "naac_requirement"},
            )
            job_payload = create_response.json()
            status_response = client.get(f"/api/ingest/{job_payload['job_id']}")
        finally:
            app.dependency_overrides.clear()

        payload = status_response.json()
        self.assertEqual(create_response.status_code, 202)
        self.assertEqual(status_response.status_code, 200)
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["result"]["total_sections"], 1)
        self.assertEqual(
            payload["result"]["sections"][0]["section_header"],
            "1.1 Curricular Planning",
        )


if __name__ == "__main__":
    unittest.main()
