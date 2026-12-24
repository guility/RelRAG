"""Parser for .docx (Office Open XML Word)."""

import io
from pathlib import Path
from zipfile import BadZipFile

from docx import Document as DocxDocument
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult, join_source_parts
from relrag.infrastructure.document_parsers.metadata_keys import (
    PARSER_KEY_TO_CANONICAL,
    normalize_value_for_storage,
)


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
            str_val = normalize_value_for_storage(val)
        result[canonical_key] = (str_val, ptype)
    return result


def parse_docx(data: bytes, filename: str | None = None) -> ParseResult:
    """Extract text and metadata from .docx bytes."""
    try:
        doc = DocxDocument(io.BytesIO(data))
    except (PackageNotFoundError, BadZipFile) as e:
        raise ValueError("Invalid or corrupted docx file") from e
    parts: list[tuple[str, dict[str, object]]] = []
    paragraph_number = 0
    table_row_number = 0
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, doc)
            paragraph_number += 1
            if paragraph.text.strip():
                parts.append(
                    (
                        paragraph.text,
                        {
                            "version": 1,
                            "type": "docx_paragraph",
                            "paragraph": paragraph_number,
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
    text, source_segments = join_source_parts(parts)
    if not text:
        text = " "
    properties = _map_metadata(doc.core_properties)
    if filename:
        p = Path(filename)
        properties["source_file_name"] = (normalize_value_for_storage(p.name), PropertyType.STRING)
        properties["source_file_type"] = (normalize_value_for_storage("docx"), PropertyType.STRING)
    return ParseResult(text=text, properties=properties, source_segments=source_segments)
