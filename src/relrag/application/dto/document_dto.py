"""Document DTOs."""

import hashlib
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from relrag.domain.value_objects import SourceSegment

_VISION_KEY = b"vision\x00"


def vision_index_key(digest: bytes, version: str, extension: str) -> bytes:
    """Namespace direct upload deduplication by rendition, keeping the source SHA-256."""
    profile = hashlib.sha256(f"{version}\x00{extension.lower()}".encode()).digest()
    return _VISION_KEY + profile + digest


@dataclass
class DocumentCreateInput:
    """Input for creating a document."""

    collection_id: UUID
    content: str
    properties: dict[str, tuple[str, str]]  # key -> (value, type)
    source_hash: bytes | None = None
    source_segments: list[SourceSegment] | None = None


@dataclass
class DocumentOutput:
    """Output DTO for document."""

    id: UUID
    content: str
    source_hash: bytes
    created_at: datetime
    updated_at: datetime
    deleted_at: datetime | None

    @property
    def original_hash(self) -> bytes:
        if len(self.source_hash) == len(_VISION_KEY) + 64 and self.source_hash.startswith(_VISION_KEY):
            return self.source_hash[-32:]
        return self.source_hash
