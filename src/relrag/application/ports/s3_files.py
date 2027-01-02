from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol
from uuid import UUID

from relrag.application.dto.identity import RemovalTarget


class FileCatalog(Protocol):
    def session(self) -> AbstractAsyncContextManager["CatalogSession"]: ...


class CatalogSession(Protocol):
    async def retention(self, index: UUID, days: int | None) -> tuple[Any, ...] | None: ...
    async def reconcile(
        self,
        coll_id: UUID,
        knowledge_id: str,
        external_ref_ids: list[str],
        operation: str,
        require_ready: bool,
        replace: bool,
    ) -> int | None: ...
    async def catalog(
        self, coll_id: UUID, source_bucket: str, source_key: str, version_id: str
    ) -> tuple[Any, ...] | None: ...
    async def read(
        self, collection_id: UUID, file_reference: str, view: str, delegated: bool
    ) -> tuple[Any, ...] | None: ...
    async def passages(
        self, document_id: UUID, collection_id: UUID, file_id: UUID, knowledge: str | None
    ) -> list[tuple[Any, ...]]: ...
    async def pending(self, collection_id: UUID, file_reference: str) -> tuple[Any, ...] | None: ...
    async def find(self, file_reference: str) -> tuple[Any, ...] | None: ...
    async def classification(self, requested_collection_id: UUID) -> tuple[Any, ...] | None: ...
    async def delete(
        self,
        row: tuple[Any, ...] | None,
        removal: RemovalTarget | None,
        mode: str,
        file_reference: str,
        collection_id: UUID,
        domain: str,
        principal: str,
    ) -> tuple[bool, int | None]: ...
    async def restore_membership(
        self, collection: UUID, file_reference: str, knowledge: str
    ) -> bool: ...
    async def find_deleted(
        self, file_reference: str
    ) -> tuple[tuple[Any, ...] | None, str, tuple[Any, ...] | None]: ...
    async def restore(self, row: tuple[Any, ...] | None, tombstone_ref: str) -> bool: ...
