from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol
from uuid import UUID

from relrag.application.dto.parsed_document import ParseResult


class ChatFiles(Protocol):
    def session(self) -> AbstractAsyncContextManager["AttachmentSession"]: ...


class AttachmentSession(Protocol):
    async def prepare(
        self, owner: str, file_id: UUID, digest: bytes, parsed: ParseResult
    ) -> tuple[Any, ...] | None: ...
    async def publish(
        self,
        owner: str,
        file_id: UUID,
        digest: bytes,
        parsed: ParseResult,
        space: str,
        row: tuple[Any, ...],
        chunks: list[str],
        anchors: list[dict[str, object] | None],
        vectors: list[list[float]],
    ) -> bool: ...
    async def fail(self, owner: str, file_id: UUID, digest: bytes) -> None: ...
    async def state(self, owner: str, file_id: UUID) -> tuple[Any, ...] | None: ...
    async def read(self, owner: str, file_id: UUID, view: str) -> tuple[Any, ...] | None: ...
    async def passages(self, owner: str, file_id: UUID) -> list[tuple[Any, ...]]: ...
    async def nearest(
        self,
        owner: str,
        file_id: UUID,
        vector: list[float],
        dimensions: int,
        limit: int,
        language: str,
        terms: list[str],
    ) -> list[tuple[int, str, dict[str, object] | None, float, float]]: ...
    async def delete(self, owner: str, file_id: UUID) -> None: ...
