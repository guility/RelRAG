"""Validation shared by document ingestion, migration, and search."""

import math
from collections.abc import Sequence

SUPPORTED_HNSW_DIMENSIONS = frozenset({1024, 1536, 2048})
HALFVEC_HNSW_DIMENSIONS = frozenset({2048})


def validate_embedding_batch(
    embeddings: Sequence[Sequence[float]],
    *,
    expected_count: int,
    expected_dimensions: int,
) -> None:
    """Fail before persistence/search if an embedding provider violates its contract."""
    if expected_dimensions not in SUPPORTED_HNSW_DIMENSIONS:
        raise ValueError(
            "This prototype has HNSW indexes for dimensions 1024, 1536, and 2048; "
            f"configuration requests {expected_dimensions}"
        )
    if len(embeddings) != expected_count:
        raise ValueError(
            "Embedding provider returned an unexpected number of vectors: "
            f"expected {expected_count}, got {len(embeddings)}"
        )
    for index, embedding in enumerate(embeddings):
        if len(embedding) != expected_dimensions:
            raise ValueError(
                "Embedding dimension mismatch at vector "
                f"{index}: expected {expected_dimensions}, got {len(embedding)}"
            )
        if not all(math.isfinite(value) for value in embedding):
            raise ValueError(f"Embedding vector {index} contains a non-finite value")
