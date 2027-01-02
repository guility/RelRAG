"""Index refresh operates on an immutable, version-bound source."""

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True)
class Original:
    logical_id: UUID
    name: str
    version: str
    digest: bytes
    state: str
    document_id: UUID
    source_hash: bytes
    key: str
    mime: str | None

    @property
    def ready(self) -> bool:
        return bool(
            self.state == "ready"
            and self.document_id
            and self.digest
            and self.source_hash
            and self.key == f"blobs/{self.source_hash.hex()}"
        )


class ReindexStore(Protocol):
    @property
    def max_bytes(self) -> int: ...
    async def original(
        self, collection: UUID, knowledge: str, reference: str
    ) -> Original | None: ...
    async def enqueue(
        self,
        collection: UUID,
        knowledge: str,
        reference: str,
        original: Original,
        operation_id: UUID | None,
        *,
        incremental: bool,
    ) -> tuple[int, bool]: ...
    async def publish(
        self, collection: UUID, knowledge: str, original: Original, data: bytes
    ) -> int: ...
