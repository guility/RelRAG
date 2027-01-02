"""Unit of Work port - transactional boundary."""

from contextlib import AbstractAsyncContextManager
from typing import TYPE_CHECKING, Protocol
from uuid import UUID

from relrag.application.ports.repositories.chunk_repository import ChunkIdentity, ChunkRepository
from relrag.application.ports.repositories.collection_repository import (
    CollectionRepository,
)
from relrag.application.ports.repositories.configuration_repository import (
    ConfigurationRepository,
)
from relrag.application.ports.repositories.document_repository import DocumentRepository
from relrag.application.ports.repositories.pack_repository import PackRepository
from relrag.application.ports.repositories.permission_repository import (
    PermissionRepository,
)
from relrag.application.ports.repositories.property_repository import (
    PropertyRepository,
)
from relrag.application.ports.repositories.role_repository import RoleRepository
from relrag.application.use_cases.document.file_chunks import FileProfile

if TYPE_CHECKING:
    from relrag.application.use_cases.document.load_document import IndexSource


class UnitOfWork(Protocol):
    """Unit of Work - manages transaction and repository access."""

    @property
    def documents(self) -> DocumentRepository: ...

    @property
    def packs(self) -> PackRepository: ...

    @property
    def chunks(self) -> ChunkRepository: ...

    @property
    def collections(self) -> CollectionRepository: ...

    @property
    def properties(self) -> PropertyRepository: ...

    @property
    def configurations(self) -> ConfigurationRepository: ...

    @property
    def permissions(self) -> PermissionRepository: ...

    @property
    def roles(self) -> RoleRepository: ...

    async def lock_index_target(
        self, collection_id: UUID, source_hash: bytes, pack_id: UUID | None
    ) -> None: ...

    async def file_profile(self, file_id: UUID, *, lock: bool) -> FileProfile | None: ...

    async def reusable_chunks(
        self, source: "IndexSource", collection_id: UUID, document_prefix: str
    ) -> dict[str, UUID]: ...

    async def copy_vectors(
        self, source: "IndexSource", collection_id: UUID, pack_id: UUID, copies: list[ChunkIdentity]
    ) -> None: ...

    async def publish_extraction(
        self, source: "IndexSource", collection_id: UUID, document_id: UUID, *,
        reindex: bool = False, built: bool = False
    ) -> None: ...

    async def commit(self) -> None: ...

    async def rollback(self) -> None: ...


class UnitOfWorkFactory(Protocol):
    """Factory for creating UnitOfWork instances."""

    def __call__(self) -> AbstractAsyncContextManager[UnitOfWork]: ...
