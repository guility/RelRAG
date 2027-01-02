"""Typed boundaries for private vectors and per-knowledge chunk policies."""

from typing import Protocol
from uuid import UUID

MemoryItem = tuple[str, list[float]]
ProfileChange = tuple[str, dict[str, object] | None]


class MemoryConflict(Exception):
    """The stored memory vectors need a complete replacement."""


class MemoryStore(Protocol):
    async def update(
        self, owner: str, items: list[MemoryItem], delete_ids: list[str], replace_all: bool
    ) -> None: ...

    async def search(self, owner: str, vector: list[float], limit: int) -> list[tuple[str, float]]: ...


class ProfileStore(Protocol):
    async def profiles(
        self, collection: UUID, knowledge: str, change: ProfileChange | None
    ) -> dict[str, object]: ...
