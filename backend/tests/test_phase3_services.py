import unittest

from sqlalchemy.schema import CreateTable
from sqlalchemy.dialects import postgresql

from app.db.supabase_adapter import SupabaseChunkAdapter, parse_table_reference
from app.models.schemas import DocType
from app.models.vector_store import ChunkInsert, ChunkMetadata
from app.services.embeddings import SentenceTransformerEmbeddingService


class FakeEmbeddingModel:
    def __init__(self, outputs):
        self.outputs = outputs

    def encode(self, _value):
        return self.outputs


class PhaseThreeServiceTests(unittest.TestCase):
    def test_parse_table_reference_defaults_to_public_schema(self):
        table_ref = parse_table_reference("chunks")

        self.assertEqual(table_ref.schema, "public")
        self.assertEqual(table_ref.table, "chunks")

    def test_parse_table_reference_accepts_explicit_schema(self):
        table_ref = parse_table_reference("public.chunks")

        self.assertEqual(table_ref.schema, "public")
        self.assertEqual(table_ref.table, "chunks")

    def test_chunk_row_requires_section_header_and_dimension_match(self):
        adapter = SupabaseChunkAdapter(
            db_url="postgresql://example",
            table_name="public.chunks",
            embedding_dimension=384,
        )
        chunk = ChunkInsert(
            doc_type=DocType.NAAC_REQUIREMENT,
            content="Criterion 1.1 content",
            metadata=ChunkMetadata(section_header="1.1 Curricular Planning"),
            embedding=[0.1] * 384,
        )

        row = adapter._chunk_to_row(chunk)

        self.assertEqual(row["doc_type"], "naac_requirement")
        self.assertEqual(row["metadata"]["section_header"], "1.1 Curricular Planning")
        self.assertEqual(len(row["embedding"]), 384)

    def test_similarity_query_targets_expected_columns_and_filters(self):
        adapter = SupabaseChunkAdapter(
            db_url="postgresql://example",
            table_name="public.chunks",
            embedding_dimension=384,
        )

        statement = adapter.build_similarity_statement(
            query_embedding=[0.1] * 384,
            doc_type=DocType.MVSR_EVIDENCE,
            section_header="3.2 Innovation Ecosystem",
            limit=3,
        )
        compiled = statement.compile(dialect=postgresql.dialect())
        compiled_sql = str(compiled)

        self.assertIn("public.chunks", compiled_sql)
        self.assertIn("doc_type", compiled_sql)
        self.assertIn("metadata ->>", compiled_sql)
        self.assertIn("embedding", compiled_sql)
        self.assertIn("LIMIT", compiled_sql)
        self.assertIn("3.2 Innovation Ecosystem", compiled.params.values())
        self.assertIn([0.1] * 384, compiled.params.values())

    def test_store_table_definition_enforces_section_header_constraint(self):
        adapter = SupabaseChunkAdapter(
            db_url="postgresql://example",
            table_name="public.chunks",
            embedding_dimension=384,
        )

        create_table_sql = str(CreateTable(adapter.table).compile(dialect=postgresql.dialect()))

        self.assertIn("CHECK", create_table_sql)
        self.assertIn("section_header", create_table_sql)

    def test_embedding_service_returns_384_dimension_vector(self):
        service = SentenceTransformerEmbeddingService(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            expected_dimension=384,
            model_loader=lambda _name: FakeEmbeddingModel([0.2] * 384),
        )

        vector = service.embed_text("Compare section 3")

        self.assertEqual(len(vector), 384)
        self.assertAlmostEqual(vector[0], 0.2)

    def test_embedding_service_rejects_dimension_mismatch(self):
        service = SentenceTransformerEmbeddingService(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            expected_dimension=384,
            model_loader=lambda _name: FakeEmbeddingModel([0.2] * 383),
        )

        with self.assertRaises(ValueError):
            service.embed_text("Compare section 3")

    def test_embedding_service_rejects_blank_batch_entries(self):
        service = SentenceTransformerEmbeddingService(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            expected_dimension=384,
            model_loader=lambda _name: FakeEmbeddingModel([[0.2] * 384, [0.3] * 384]),
        )

        with self.assertRaises(ValueError):
            service.embed_texts(["valid", "   "])


if __name__ == "__main__":
    unittest.main()
