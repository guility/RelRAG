"""Parser for .docx (Office Open XML Word)."""

import io
import re
from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile

from docx import Document as DocxDocument
from docx.document import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.parts.image import ImagePart
from docx.table import Table
from docx.text.paragraph import Paragraph
from PIL import Image

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult, join_source_parts
from relrag.infrastructure.document_parsers.image_parser import NoImageTextError, parse_image
from relrag.infrastructure.document_parsers.metadata_keys import (
    PARSER_KEY_TO_CANONICAL,
    normalize_value_for_storage,
)
from relrag.infrastructure.document_parsers.vision import ImageReader


def _map_metadata(core_props: object) -> dict[str, tuple[str, PropertyType]]:
    """Map docx core properties to canonical keys."""
    result: dict[str, tuple[str, PropertyType]] = {}
    cp = core_props
    raw: dict[str, str | object | None] = {}
    for name in ("title", "subject", "author", "created", "modified", "last_modified_by", "language"):
        if hasattr(cp, name):
            raw[name] = getattr(cp, name)
    for parser_key, val in raw.items():
        if val is None or val == "":
            continue
        canon = PARSER_KEY_TO_CANONICAL.get(parser_key)
        if not canon:
            continue
        canonical_key, ptype = canon
        if ptype == PropertyType.DATE and hasattr(val, "isoformat"):
            str_val = val.isoformat()
        else:
            str_val = normalize_value_for_storage(str(val))
        result[canonical_key] = (str_val, ptype)
    return result


_MAX_SCAN_PIXELS = 64_000_000
_MAX_SCAN_IMAGES = 64


def _scanned_paragraphs(doc: Document) -> list[tuple[str, dict[str, object]]]:
    """Read only images referenced by body paragraphs, never thumbnails or remote links."""
    parts: list[tuple[str, dict[str, object]]] = []
    seen: set[str] = set()
    remaining = _MAX_SCAN_PIXELS
    for number, paragraph in enumerate(doc.paragraphs, 1):
        for blip in paragraph._p.iter(qn("a:blip")):
            ref = blip.get(qn("r:embed"))
            if not ref or ref in seen:
                continue
            image = doc.part.related_parts.get(ref)
            if not isinstance(image, ImagePart):
                continue
            seen.add(ref)
            if len(seen) > _MAX_SCAN_IMAGES:
                raise ValueError("DOCX exceeds the OCR image count limit")
            with Image.open(io.BytesIO(image.blob)) as source:
                remaining -= source.width * source.height
            if remaining < 0:
                raise ValueError("DOCX exceeds the OCR pixel limit")
            try:
                text = parse_image(image.blob).text
            except NoImageTextError:
                continue
            # Recognized text is not in the rendered DOM. Focus the containing paragraph.
            location = {"version": 1, "type": "docx_paragraph", "paragraph": number, "ocr": True}
            parts.append((text, location))
    return parts


def _describe_drawings(doc: Document, images: ImageReader) -> set[CT_P]:
    """Replace drawing nodes on the in-memory copy, including those inside table cells."""
    vml = "{urn:schemas-microsoft-com:vml}imagedata"
    illustrated: set[CT_P] = set()
    for node in list(doc.element.body.iter(qn("w:drawing"), qn("w:pict"))):
        captions = []
        for blip in node.iter(qn("a:blip"), vml):
            ref = blip.get(qn("r:embed")) or blip.get(qn("r:id"))
            image = doc.part.related_parts.get(ref) if ref else None
            if isinstance(image, ImagePart):
                captions.append(images.describe(image.blob))
        if captions:
            illustrated.update(p for p in node.iterancestors() if isinstance(p, CT_P))
            text = OxmlElement("w:t")
            text.text = " " + " ".join(captions) + " "
            node.getparent().replace(node, text)
    return illustrated


def parse_docx(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    """Extract text and metadata from .docx bytes."""
    try:
        doc = DocxDocument(io.BytesIO(data))
    except (PackageNotFoundError, BadZipFile) as e:
        raise ValueError("Invalid or corrupted docx file") from e
    illustrated = _describe_drawings(doc, images) if images else set()
    parts: list[tuple[str, dict[str, object]]] = []
    paragraph_number = 0
    table_row_number = 0
    headings: dict[int, int] = {}
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, doc)
            paragraph_number += 1
            if paragraph.text.strip():
                style = paragraph.style
                level = re.fullmatch(r"Heading\s*([1-6])", style.name or "", re.I) if style else None
                if level:
                    headings[len(parts)] = int(level[1])
                parts.append(
                    (
                        paragraph.text,
                        {
                            "version": 1,
                            "type": "docx_paragraph",
                            "paragraph": paragraph_number,
                            **({"image": True} if child in illustrated else {}),
                        },
                    )
                )
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            for row in table.rows:
                table_row_number += 1
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(
                        (
                            " ".join(cells),
                        {
                            "version": 1,
                            "type": "docx_table_row",
                            "row": table_row_number,
                        },
                        )
                    )
    if not parts and not images:
        parts = _scanned_paragraphs(doc)
    text, source_segments = join_source_parts(parts)
    for index, depth in headings.items():
        source_segments[index] = replace(source_segments[index], heading=depth)
    if not text:
        text = " "
    properties = _map_metadata(doc.core_properties)
    if filename:
        p = Path(filename)
        properties["source_file_name"] = (normalize_value_for_storage(p.name), PropertyType.STRING)
        properties["source_file_type"] = (normalize_value_for_storage("docx"), PropertyType.STRING)
    return ParseResult(text=text, properties=properties, source_segments=source_segments)
