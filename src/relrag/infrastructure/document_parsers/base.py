"""Base protocol for document parsers."""

from typing import Protocol

from relrag.application.dto.parsed_document import ParseResult as ParseResult
from relrag.domain.value_objects import SourceSegment


def join_source_parts(
    parts: list[tuple[str, dict[str, object]]],
    separator: str = "\n\n",
) -> tuple[str, list[SourceSegment]]:
    """Join parser parts and keep each part's range in the resulting text."""
    text_parts: list[str] = []
    segments: list[SourceSegment] = []
    offset = 0
    for text, location in parts:
        if not text:
            continue
        if text_parts:
            text_parts.append(separator)
            offset += len(separator)
        start = offset
        text_parts.append(text)
        offset += len(text)
        segments.append(SourceSegment(start=start, end=offset, location=location))
    return "".join(text_parts), segments


class DocumentParser(Protocol):
    """Parser that extracts text and metadata from file bytes."""

    def parse(
        self,
        data: bytes,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> ParseResult:
        """Extract text and metadata. Raises on unsupported format or parse error."""
        ...
