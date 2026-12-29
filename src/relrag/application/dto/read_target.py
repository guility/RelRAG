"""Read scope delegated by an authenticated application."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReadTarget:
    """A KB search (optionally one upload) or a single file read without search."""

    collection_id: str
    knowledge_id: str | None = None
    file_id: str | None = None
