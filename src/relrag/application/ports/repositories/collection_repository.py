"""Collection repository port."""

from typing import Protocol
from uuid import UUID

from relrag.domain.entities import Collection


class CollectionRepository(Protocol):
    """Port for collection persistence."""

    async def get_by_id(
        self, collection_id: UUID, include_deleted: bool = False
    ) -> Collection | None: ...

    async def get_search_classification(self, collection_id: UUID) -> str | None: ...

    async def list_public_search_indexes(self) -> list[UUID]: ...

    async def list_by_subject(
        self, subject: str, *, cursor: str | None = None, limit: int = 20
    ) -> tuple[list[Collection], str | None]: ...

    async def list(
        self,
        *,
        cursor: str | None = None,
        limit: int = 20,
        include_deleted: bool = False,
    ) -> tuple[list[Collection], str | None]: ...

    async def create(self, collection: Collection) -> Collection: ...

    async def update(self, collection: Collection) -> None: ...

    async def soft_delete(self, collection_id: UUID) -> None: ...

    async def hard_delete(self, collection_id: UUID) -> None: ...
