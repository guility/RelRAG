"""Embedding provider port - OpenAI compatible API."""

from typing import Protocol


class EmbeddingCheckpoint(Protocol):
    """Persist completed batches independently of the provider's HTTP scheduling."""

    scope: bytes | None
    reused: int

    async def prepare(self) -> bool: ...

    def restore(self, offset: int, texts: list[str]) -> list[list[float]] | None: ...

    async def confirm(self, offset: int, texts: list[str], vectors: list[list[float]]) -> None: ...


class EmbeddingProvider(Protocol):
    """Port for generating text embeddings."""

    async def embed(
        self, texts: list[str], *, checkpoint: EmbeddingCheckpoint | None = None
    ) -> list[list[float]]: ...
