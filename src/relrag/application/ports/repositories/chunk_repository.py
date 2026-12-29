"""Chunk repository port."""

from typing import NamedTuple, Protocol
from uuid import UUID

from relrag.application.search_timing import SearchTiming
from relrag.domain.entities import Chunk


class ChunkIdentity(NamedTuple):
    """Citation identity within one pack, independent of the stored embedding."""

    id: UUID
    position: int
    content: str
    source_location: dict[str, object] | None


class ChunkRepository(Protocol):
    """Port for chunk persistence."""

    async def create_batch(self, chunks: list[Chunk]) -> list[Chunk]: ...

    async def delete_by_pack_id(self, pack_id: UUID) -> list[ChunkIdentity]: ...

    async def get_by_pack_id(self, pack_id: UUID) -> list[Chunk]: ...

    async def search(
        self,
        query_embedding: list[float],
        collection_id: UUID | None = None,
        query_fts: str | None = None,
        vector_weight: float = 0.6,
        fts_weight: float = 0.25,
        trigram_weight: float = 0.15,
        limit: int = 10,
        candidate_limit: int = 100,
        fusion: str = "rrf",
        retrieval_mode: str = "hybrid",
        rrf_k: int = 60,
        trigram_threshold: float = 0.6,
        trigram_mode: str = "word_similarity",
        property_filters: dict[str, object] | None = None,
        collection_ids: list[UUID] | None = None,
        ef_search: int | None = None,
        timing: SearchTiming | None = None,
        allow_managed: bool = False,
    ) -> list[dict[str, object]]: ...
