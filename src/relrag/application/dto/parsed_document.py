"""Values returned by file extraction independent of a parser backend."""

from typing import Protocol

from relrag.domain.value_objects import PropertyType, SourceSegment


class ParseResult:
    """Result of parsing a file: extracted text and normalized properties."""

    __slots__ = (
        "text",
        "properties",
        "source_segments",
        "preview",
        "heading_levels",
        "image_source_hash",
        "block_locations",
    )

    def __init__(
        self,
        text: str,
        properties: dict[str, tuple[str, PropertyType]],
        source_segments: list[SourceSegment] | None = None,
    ) -> None:
        self.preview: bytes | None = None
        self.image_source_hash: bytes | None = None
        self.heading_levels: dict[int, int] = {}
        self.block_locations: dict[int, dict[str, object]] = {}
        self.text = text
        self.properties = properties
        self.source_segments = source_segments or []


class ParseFile(Protocol):
    def __call__(
        self, data: bytes, filename: str | None = None, content_type: str | None = None
    ) -> ParseResult: ...
