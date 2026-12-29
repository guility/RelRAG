"""Parser for .pptx (PowerPoint)."""

import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.oxml.ns import qn

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult, join_source_parts
from relrag.infrastructure.document_parsers.metadata_keys import (
    normalize_value_for_storage,
)
from relrag.infrastructure.document_parsers.vision import ImageReader


def _pictures(element: Any, part: Any, images: ImageReader) -> Iterator[str]:
    # Only embedded pictures and fills. A linked shape may have no image relationship.
    for blip in element.iter(qn("a:blip")):
        ref = blip.get(qn("r:embed"))
        if ref:
            yield images.describe(part.get_image(ref).blob)


def _slide_parts(shapes: Any, images: ImageReader | None) -> Iterator[str]:
    for shape in shapes:
        if images and hasattr(shape, "shapes"):
            yield from _slide_parts(shape.shapes, images)
            continue
        if images:
            yield from _pictures(shape.element, shape.part, images)
        if hasattr(shape, "text") and shape.text:
            yield shape.text


def parse_pptx(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    """Extract text from slides and core properties from .pptx."""
    try:
        prs = Presentation(io.BytesIO(data))
    except Exception as e:
        raise ValueError(f"Invalid or corrupted pptx file: {e}") from e
    parts: list[tuple[str, dict[str, object]]] = []
    for slide_number, slide in enumerate(prs.slides, start=1):
        slide_parts: list[str] = []
        if images:
            for background in slide.element.xpath("./p:cSld/p:bg"):
                slide_parts.extend(_pictures(background, slide.part, images))
        slide_parts.extend(_slide_parts(slide.shapes, images))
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
