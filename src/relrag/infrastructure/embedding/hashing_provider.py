"""Deterministic feature-hashing embeddings for isolated local smoke tests.

This provider is not a semantic embedding model and must not be used for
production retrieval or quality evaluation. It exists so the full ingestion,
pgvector, ACL, and retrieval plumbing can be exercised without external API
credentials.
"""

import hashlib
import math
import re

from relrag.application.ports.embedding_provider import EmbeddingCheckpoint


class HashingEmbeddingProvider:
    """Produce normalized fixed-width vectors from word and character features."""

    def __init__(self, dimensions: int = 1536) -> None:
        if dimensions < 64:
            raise ValueError("Hashing embeddings require at least 64 dimensions")
        self._dimensions = dimensions

    async def embed(
        self, texts: list[str], *, checkpoint: EmbeddingCheckpoint | None = None
    ) -> list[list[float]]:
        """Return deterministic feature-hashing vectors for each input string."""
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self._dimensions
            words = re.findall(r"[\w]+", text.casefold(), flags=re.UNICODE)
            features = [f"w:{word}" for word in words]
            for word in words:
                bounded = f"^{word}$"
                features.extend(
                    f"c:{bounded[index:index + 3]}"
                    for index in range(max(0, len(bounded) - 2))
                )
            for feature in features:
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                value = int.from_bytes(digest, "big")
                index = value % self._dimensions
                vector[index] += 1.0 if value & (1 << 63) else -1.0
            norm = math.sqrt(sum(component * component for component in vector))
            if norm:
                vector = [component / norm for component in vector]
            vectors.append(vector)
        return vectors
