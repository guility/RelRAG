"""Parser for PDF."""

import io
from pathlib import Path
from typing import Any

from pypdf import PageObject, PdfReader

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult, join_source_parts
from relrag.infrastructure.document_parsers.metadata_keys import (
    PARSER_KEY_TO_CANONICAL,
    normalize_value_for_storage,
)
from relrag.infrastructure.document_parsers.vision import ImageReader


def _pdf_text(value: str) -> str:
    # PostgreSQL text and JSONB reject NUL. Preserve word boundaries and offsets
    # before deriving page anchors, chunks and the cached extraction.
    return value.replace("\x00", " ")


def _parse_pdf_date(value: str | None) -> str:
    """Convert PDF date string (D:YYYYMMDD...) to ISO-like string."""
    if not value or not value.startswith("D:"):
        return normalize_value_for_storage(value)
    s = value[2:].strip()
    if len(s) >= 8:
        y, m, d = s[:4], s[4:6], s[6:8]
        return f"{y}-{m}-{d}"
    return value


def _map_metadata(reader: PdfReader) -> dict[str, tuple[str, PropertyType]]:
    """Map PDF metadata to canonical keys."""
    result: dict[str, tuple[str, PropertyType]] = {}
    meta = reader.metadata
    if not meta:
        return result
    raw_map: dict[str, str] = {}
    for key in ("/Title", "/Author", "/Subject", "/Creator", "/Producer", "/CreationDate", "/ModDate", "/Lang"):
        if key in meta:
            raw_map[key] = _pdf_text(str(meta[key])) if meta[key] is not None else ""
    for parser_key, val in raw_map.items():
        if not val:
            continue
        canon = PARSER_KEY_TO_CANONICAL.get(parser_key)
        if not canon:
            continue
        canonical_key, ptype = canon
        if "Date" in parser_key:
            str_val = _parse_pdf_date(val)
        else:
            str_val = normalize_value_for_storage(val)
        result[canonical_key] = (str_val, ptype)
    return result


def _page_text(page: PageObject, images: ImageReader) -> str:
    """Follow PDF paint order, including repeated Do commands and images nested in forms."""
    resources = page.images
    keys = {(key,) if isinstance(key, str) else tuple(key) for key in resources.keys()}
    if not keys:
        return page.extract_text()
    items: list[str | tuple[str, ...]] = []
    path: list[str] = []
    inline = 0

    def before(op: bytes, args: Any, *_: Any) -> None:
        if op == b"Do" and args:
            path.append(str(args[0]))

    def after(op: bytes, args: Any, *_: Any) -> None:
        nonlocal inline
        if op == b"Do" and args:
            if tuple(path) in keys:
                items.append(tuple(path))
            path.pop()
        elif op == b"INLINE IMAGE":
            items.append((f"~{inline}~",))
            inline += 1

    def text(value: str, *_: Any) -> None:
        items.append(value)

    # pypdf may swallow exceptions inside form visitors. Resolve pixels only after traversal.
    page.extract_text(visitor_operand_before=before, visitor_operand_after=after, visitor_text=text)
    if not items:
        # pypdf skips every visitor on resource-less pages, even when BI/EI is present.
        items.extend((key,) for key in resources.keys() if isinstance(key, str) and key.startswith("~"))
    parts = []
    for item in items:
        if isinstance(item, str):
            parts.append(item)
        else:
            picture = resources[item[0] if len(item) == 1 else list(item)]
            if not picture.data:
                raise ValueError("Unable to extract PDF image")
            parts.append("\n" + images.describe(picture.data) + "\n")
    return "".join(parts)


def parse_pdf(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    """Extract text and metadata from PDF bytes."""
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as e:
        raise ValueError(f"Invalid or corrupted PDF: {e}") from e
    parts: list[tuple[str, dict[str, object]]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        t = _pdf_text((_page_text(page, images) if images else page.extract_text()) or "")
        if t.strip():
            parts.append((t, {"version": 1, "type": "pdf_page", "page": page_number}))
    text, source_segments = join_source_parts(parts)
    if not text:
        text = " "
    properties = _map_metadata(reader)
    properties["page_count"] = (str(len(reader.pages)), PropertyType.INT)
    if filename:
        p = Path(filename)
        properties["source_file_name"] = (_pdf_text(p.name), PropertyType.STRING)
        properties["source_file_type"] = (normalize_value_for_storage("pdf"), PropertyType.STRING)
    return ParseResult(text=text, properties=properties, source_segments=source_segments)
