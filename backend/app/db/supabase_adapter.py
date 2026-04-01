"""
Supabase/Postgres adapter for the public.chunks vector store.

Phase 3 introduces the exact table mapping used by later ingestion and query
workflows without prematurely wiring agent logic into the API routes.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    Column,
    MetaData,
    Table,
    Text,
    create_engine,
    func,
    insert,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from app.models.schemas import DocType
from app.models.vector_store import ChunkInsert, ChunkMatch, ChunkRecord

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class SupabaseTableRef:
    """Normalized schema and table name for the Supabase vector store."""

    schema: str
    table: str

    @property
    def qualified_name(self) -> str:
        """Return the schema-qualified SQL identifier."""
        return f'"{self.schema}"."{self.table}"'


def parse_table_reference(table_name: str) -> SupabaseTableRef:
    """Parse SUPABASE_TABLE values like 'chunks' or 'public.chunks'."""
    raw_value = table_name.strip()

    if not raw_value:
        raise ValueError("SUPABASE_TABLE cannot be blank.")

    if raw_value.count(".") > 1:
        raise ValueError("SUPABASE_TABLE must be 'table' or 'schema.table'.")

    if "." in raw_value:
        schema_name, normalized_table = raw_value.split(".", maxsplit=1)
    else:
        schema_name, normalized_table = "public", raw_value

    if not IDENTIFIER_PATTERN.fullmatch(schema_name):
        raise ValueError(f"Invalid schema name '{schema_name}'.")

    if not IDENTIFIER_PATTERN.fullmatch(normalized_table):
        raise ValueError(f"Invalid table name '{normalized_table}'.")

    return SupabaseTableRef(schema=schema_name, table=normalized_table)


class SupabaseChunkAdapter:
    """Direct adapter for read and insert operations against public.chunks."""

    def __init__(
        self,
        *,
        db_url: str,
        table_name: str,
        embedding_dimension: int,
        engine: Engine | None = None,
    ) -> None:
        self.db_url = db_url
        self.table_ref = parse_table_reference(table_name)
        self.embedding_dimension = embedding_dimension
        self._engine = engine
        self._session_factory: sessionmaker | None = None
        self._store_ready = False
        self.metadata = MetaData()
        self.constraint_name = f"ck_{self.table_ref.table}_section_header"
        self.table = Table(
            self.table_ref.table,
            self.metadata,
            Column("doc_type", Text, nullable=False),
            Column("content", Text, nullable=False),
            Column("metadata", JSONB, nullable=False),
            Column("embedding", Vector(self.embedding_dimension), nullable=False),
            CheckConstraint(
                "(jsonb_typeof(metadata) = 'object' "
                "and metadata ? 'section_header' "
                "and btrim(coalesce(metadata ->> 'section_header', '')) <> '')",
                name=self.constraint_name,
            ),
            schema=self.table_ref.schema,
        )

    @property
    def engine(self) -> Engine:
        """Lazily create the SQLAlchemy engine."""
        if self._engine is None:
            self._engine = create_engine(self.db_url, future=True, pool_pre_ping=True)
        return self._engine

    @property
    def session_factory(self) -> sessionmaker:
        """Lazily create the session factory."""
        if self._session_factory is None:
            self._session_factory = sessionmaker(bind=self.engine, future=True)
        return self._session_factory

    def ensure_store(self) -> None:
        """Ensure the vector extension, table, and supporting indexes exist."""
        if self._store_ready:
            return

        with self.engine.begin() as connection:
            connection.execute(text("create extension if not exists vector"))

        self.metadata.create_all(self.engine, tables=[self.table])

        table_name = self.table_ref.qualified_name
        base_index = f"{self.table_ref.table}_chunks"
        regclass_name = f"{self.table_ref.schema}.{self.table_ref.table}"

        with self.engine.begin() as connection:
            connection.execute(
                text(
                    f"""
                    DO $$
                    BEGIN
                        IF NOT EXISTS (
                            SELECT 1
                            FROM pg_constraint
                            WHERE conname = '{self.constraint_name}'
                              AND conrelid = to_regclass('{regclass_name}')
                        ) THEN
                            ALTER TABLE {table_name}
                            ADD CONSTRAINT {self.constraint_name}
                            CHECK (
                                jsonb_typeof(metadata) = 'object'
                                AND metadata ? 'section_header'
                                AND btrim(coalesce(metadata ->> 'section_header', '')) <> ''
                            );
                        END IF;
                    END
                    $$;
                    """
                )
            )
            connection.execute(
                text(
                    f"create index if not exists ix_{base_index}_doc_type "
                    f"on {table_name} (doc_type)"
                )
            )
            connection.execute(
                text(
                    f"create index if not exists ix_{base_index}_section_header "
                    f"on {table_name} ((metadata ->> 'section_header'))"
                )
            )
            connection.execute(
                text(
                    f"create index if not exists ix_{base_index}_metadata "
                    f"on {table_name} using gin (metadata)"
                )
            )
            connection.execute(
                text(
                    f"create index if not exists ix_{base_index}_embedding "
                    f"on {table_name} using ivfflat (embedding vector_cosine_ops) "
                    f"with (lists = 100)"
                )
            )

        self._store_ready = True

    def ping(self) -> bool:
        """Check whether the configured database can be reached."""
        with self.engine.connect() as connection:
            connection.execute(text("select 1"))
        return True

    def insert_chunks(self, chunks: Sequence[ChunkInsert]) -> int:
        """Insert chunk rows targeting the public.chunks schema."""
        if not chunks:
            return 0
        self.ensure_store()

        rows = [self._chunk_to_row(chunk) for chunk in chunks]

        with self.session_factory.begin() as session:
            session.execute(insert(self.table), rows)

        return len(rows)

    def fetch_chunks(
        self,
        *,
        doc_type: DocType | str | None = None,
        section_header: str | None = None,
        limit: int = 100,
    ) -> list[ChunkRecord]:
        """Fetch chunks with optional doc_type and section header filters."""
        self.ensure_store()
        statement = self.build_fetch_statement(
            doc_type=doc_type,
            section_header=section_header,
            limit=limit,
        )

        with self.session_factory() as session:
            rows = session.execute(statement).mappings().all()

        return [self._mapping_to_chunk_record(row) for row in rows]

    def similarity_search(
        self,
        query_embedding: Sequence[float],
        *,
        doc_type: DocType | str | None = None,
        section_header: str | None = None,
        limit: int = 5,
    ) -> list[ChunkMatch]:
        """Run cosine-distance similarity search against the embedding column."""
        self.ensure_store()
        statement = self.build_similarity_statement(
            query_embedding=query_embedding,
            doc_type=doc_type,
            section_header=section_header,
            limit=limit,
        )

        with self.session_factory() as session:
            rows = session.execute(statement).mappings().all()

        return [self._mapping_to_chunk_match(row) for row in rows]

    def count_chunks(self, *, doc_type: DocType | str | None = None) -> int:
        """Count stored chunks, optionally filtered by document type."""
        self.ensure_store()
        statement = select(func.count()).select_from(self.table)

        if doc_type is not None:
            statement = statement.where(self.table.c.doc_type == self._normalize_doc_type(doc_type))

        with self.session_factory() as session:
            return int(session.execute(statement).scalar_one())

    def build_fetch_statement(
        self,
        *,
        doc_type: DocType | str | None = None,
        section_header: str | None = None,
        limit: int = 100,
    ):
        """Build the filtered select statement for chunk retrieval."""
        statement = select(
            self.table.c.doc_type,
            self.table.c.content,
            self.table.c.metadata,
        )

        if doc_type is not None:
            statement = statement.where(self.table.c.doc_type == self._normalize_doc_type(doc_type))

        if section_header is not None:
            statement = statement.where(self.table.c.metadata["section_header"].astext == section_header)

        return statement.limit(limit)

    def build_similarity_statement(
        self,
        *,
        query_embedding: Sequence[float],
        doc_type: DocType | str | None = None,
        section_header: str | None = None,
        limit: int = 5,
    ):
        """Build the cosine-distance similarity query for future agents."""
        normalized_embedding = self._normalize_embedding(query_embedding)
        distance_column = self.table.c.embedding.cosine_distance(normalized_embedding).label("distance")

        statement = select(
            self.table.c.doc_type,
            self.table.c.content,
            self.table.c.metadata,
            distance_column,
        )

        if doc_type is not None:
            statement = statement.where(self.table.c.doc_type == self._normalize_doc_type(doc_type))

        if section_header is not None:
            statement = statement.where(self.table.c.metadata["section_header"].astext == section_header)

        return statement.order_by(distance_column).limit(limit)

    def _chunk_to_row(self, chunk: ChunkInsert) -> dict[str, Any]:
        """Serialize a validated chunk into the exact public.chunks row mapping."""
        metadata = chunk.metadata.model_dump()

        if "section_header" not in metadata or not str(metadata["section_header"]).strip():
            raise ValueError("Chunk metadata must include a non-empty section_header.")

        return {
            "doc_type": chunk.doc_type.value,
            "content": chunk.content,
            "metadata": metadata,
            "embedding": self._normalize_embedding(chunk.embedding),
        }

    def _mapping_to_chunk_record(self, row: Any) -> ChunkRecord:
        """Convert a database row mapping into a typed chunk record."""
        return ChunkRecord(
            doc_type=DocType(row["doc_type"]),
            content=row["content"],
            metadata=row["metadata"],
        )

    def _mapping_to_chunk_match(self, row: Any) -> ChunkMatch:
        """Convert a database row mapping into a typed search result."""
        return ChunkMatch(
            doc_type=DocType(row["doc_type"]),
            content=row["content"],
            metadata=row["metadata"],
            distance=float(row["distance"]),
        )

    def _normalize_doc_type(self, doc_type: DocType | str) -> str:
        """Normalize document type inputs to their stored string value."""
        if isinstance(doc_type, DocType):
            return doc_type.value
        return DocType(doc_type).value

    def _normalize_embedding(self, embedding: Sequence[float]) -> list[float]:
        """Validate and normalize vectors to the configured dimension."""
        normalized = [float(value) for value in embedding]

        if len(normalized) != self.embedding_dimension:
            raise ValueError(
                f"Embedding dimension mismatch. Expected {self.embedding_dimension}, "
                f"received {len(normalized)}."
            )

        return normalized
