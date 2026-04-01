"""
Embedding service wrappers for sentence-transformers models.

Phase 3 keeps embedding concerns isolated so later agent pipelines can request
consistent 384-dimensional vectors without duplicating validation logic.
"""

from __future__ import annotations

from typing import Callable, Sequence

from sentence_transformers import SentenceTransformer


class SentenceTransformerEmbeddingService:
    """Lazy embedding service with strict dimensionality validation."""

    def __init__(
        self,
        *,
        model_name: str,
        expected_dimension: int,
        model_loader: Callable[[str], SentenceTransformer] | None = None,
    ) -> None:
        self.model_name = model_name
        self.expected_dimension = expected_dimension
        self._model_loader = model_loader or SentenceTransformer
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Load the sentence-transformers model on first use."""
        if self._model is None:
            self._model = self._model_loader(self.model_name)
        return self._model

    def embed_text(self, text: str) -> list[float]:
        """Embed a single string into a strict fixed-size vector."""
        normalized = text.strip()

        if not normalized:
            raise ValueError("Text to embed cannot be blank.")

        raw_vector = self.model.encode(normalized)
        return self._normalize_vector(raw_vector)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed multiple strings while preserving exact vector dimensions."""
        normalized = [text.strip() for text in texts]

        if not normalized:
            raise ValueError("At least one non-empty text is required for embedding.")

        blank_indexes = [index for index, text in enumerate(normalized) if not text]

        if blank_indexes:
            joined_indexes = ", ".join(str(index) for index in blank_indexes)
            raise ValueError(
                "Blank text entries are not allowed in batch embeddings. "
                f"Invalid indexes: {joined_indexes}."
            )

        raw_vectors = self.model.encode(normalized)

        if hasattr(raw_vectors, "tolist"):
            raw_vectors = raw_vectors.tolist()

        return [self._normalize_vector(vector) for vector in raw_vectors]

    def _normalize_vector(self, vector: Sequence[float]) -> list[float]:
        """Convert model output to floats and validate dimension consistency."""
        if hasattr(vector, "tolist"):
            vector = vector.tolist()

        normalized = [float(value) for value in vector]

        if len(normalized) != self.expected_dimension:
            raise ValueError(
                f"Embedding dimension mismatch. Expected {self.expected_dimension}, "
                f"received {len(normalized)}."
            )

        return normalized
