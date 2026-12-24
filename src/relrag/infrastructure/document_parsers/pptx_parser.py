"""Parser for .pptx (PowerPoint)."""

import io
from pathlib import Path

from pptx import Presentation

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult, join_source_parts
from relrag.infrastructure.document_parsers.metadata_keys import (
    normalize_value_for_storage,
)


def parse_pptx(data: bytes, filename: str | None = None) -> ParseResult:
    """Extract text from slides and core properties from .pptx."""
    try:
        prs = Presentation(io.BytesIO(data))
    except Exception as e:
        raise ValueError(f"Invalid or corrupted pptx file: {e}") from e
    parts: list[tuple[str, dict[str, object]]] = []
    for slide_number, slide in enumerate(prs.slides, start=1):
        slide_parts: list[str] = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                slide_parts.append(shape.text)
        slide_text = "\n".join(slide_parts).strip()
        if slide_text:
            parts.append(
                (slide_text, {"version": 1, "type": "pptx_slide", "slide": slide_number})
            )
    text, source_segments = join_source_parts(parts)
    if not text:
        text = " "
    properties: dict[str, tuple[str, PropertyType]] = {}
    cp = prs.core_properties
    if cp.title:
        properties["title"] = (normalize_value_for_storage(cp.title), PropertyType.STRING)
    if cp.author:
        properties["author"] = (normalize_value_for_storage(cp.author), PropertyType.STRING)
    if cp.created:
        properties["created_date"] = (cp.created.isoformat(), PropertyType.DATE)
    if cp.modified:
        properties["modified_date"] = (cp.modified.isoformat(), PropertyType.DATE)
    if cp.last_modified_by:
        properties["author"] = (normalize_value_for_storage(cp.last_modified_by), PropertyType.STRING)
    properties["page_count"] = (str(len(prs.slides)), PropertyType.INT)
    if filename:
        p = Path(filename)
        properties["source_file_name"] = (normalize_value_for_storage(p.name), PropertyType.STRING)
        properties["source_file_type"] = (normalize_value_for_storage("pptx"), PropertyType.STRING)
    return ParseResult(text=text, properties=properties, source_segments=source_segments)
