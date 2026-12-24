"""Registry: select parser by extension/MIME and return normalized ParseResult."""

import json
import re
from collections.abc import Callable
from pathlib import Path

from relrag.domain.value_objects import SourceSegment
from relrag.infrastructure.document_parsers.base import ParseResult
from relrag.infrastructure.document_parsers.docx_parser import parse_docx
from relrag.infrastructure.document_parsers.eml_parser import parse_eml
from relrag.infrastructure.document_parsers.epub_parser import parse_epub
from relrag.infrastructure.document_parsers.fb2_parser import parse_fb2
from relrag.infrastructure.document_parsers.html_parser import parse_html
from relrag.infrastructure.document_parsers.image_parser import parse_image
from relrag.infrastructure.document_parsers.office_parser import parse_doc, parse_xls
from relrag.infrastructure.document_parsers.pdf_parser import parse_pdf
from relrag.infrastructure.document_parsers.pptx_parser import parse_pptx
from relrag.infrastructure.document_parsers.text_parser import (
    parse_csv,
    parse_md,
    parse_tsv,
    parse_txt,
)
from relrag.infrastructure.document_parsers.xlsx_parser import parse_xlsx

# extension (lower) -> parse function
_PARSERS_BY_EXT: dict[str, Callable[..., ParseResult]] = {
    "txt": parse_txt,
    "md": parse_md,
    "csv": parse_csv,
    "tsv": parse_tsv,
    "docx": parse_docx,
    "doc": parse_doc,
    "pdf": parse_pdf,
    "xlsx": parse_xlsx,
    "xls": parse_xls,
    "pptx": parse_pptx,
    "epub": parse_epub,
    "eml": parse_eml,
    "fb2": parse_fb2,
    "html": parse_html,
    "htm": parse_html,
    "png": parse_image,
    "jpg": parse_image,
    "jpeg": parse_image,
    "bmp": parse_image,
    "tif": parse_image,
    "tiff": parse_image,
    "webp": parse_image,
    "gif": parse_image,
}

# MIME -> parse function (optional fallback)
_MIME_TO_EXT: dict[str, str] = {
    "text/plain": "txt",
    "text/markdown": "md",
    "text/csv": "csv",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/msword": "doc",
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "application/vnd.ms-excel": "xls",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
    "application/epub+zip": "epub",
    "message/rfc822": "eml",
    "application/x-fictionbook+xml": "fb2",
    "text/html": "html",
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/bmp": "bmp",
    "image/tiff": "tiff",
    "image/webp": "webp",
    "image/gif": "gif",
}


def get_parser_for_filename(filename: str | None) -> Callable[..., ParseResult] | None:
    """Return parse function for given filename (by extension) or None."""
    if not filename:
        return None
    ext = Path(filename).suffix.lstrip(".").lower()
    return _PARSERS_BY_EXT.get(ext)


def get_parser_for_content_type(content_type: str | None) -> Callable[..., ParseResult] | None:
    """Return parse function for MIME type or None."""
    if not content_type:
        return None
    mime = content_type.split(";")[0].strip().lower()
    ext = _MIME_TO_EXT.get(mime)
    if not ext:
        return None
    return _PARSERS_BY_EXT.get(ext)


def parse_file(
    data: bytes,
    filename: str | None = None,
    content_type: str | None = None,
) -> ParseResult:
    """
    Select parser by filename (extension) or content_type, run it, return ParseResult.
    Raises ValueError if no parser found or parse failed.
    """
    parser = get_parser_for_filename(filename) or get_parser_for_content_type(content_type)
    if not parser:
        ext = Path(filename).suffix if filename else content_type or "unknown"
        raise ValueError(f"No parser for file type: {ext}")
    result = parser(data, filename)
    if not result.source_segments and parser in {parse_txt, parse_md, parse_html, parse_eml, parse_fb2, parse_epub}:
        # Match the rendered block ordinal, including duplicate lines in the same document.
        occurrences: dict[str, int] = {}
        for match in re.finditer(r"[^\r\n]+", result.text):
            line = " ".join(match.group().split())
            if not line:
                continue
            occurrences[line] = occurrences.get(line, 0) + 1
            result.source_segments.append(SourceSegment(match.start(), match.end(), {
                "version": 1, "type": "text_block", "block": len(result.source_segments) + 1,
                "occurrence": occurrences[line], "quote": line[:180],
            }))
    if parser in {parse_eml, parse_fb2, parse_epub}:
        # Safe, ordered, readable rendition. The original object stays in S3.
        blocks = [result.text[s.start:s.end] for s in result.source_segments]
        result.preview = json.dumps({"blocks": blocks}, ensure_ascii=False).encode()
    return result


def supported_extensions() -> list[str]:
    """Return list of supported file extensions (e.g. for frontend accept attribute)."""
    return sorted(_PARSERS_BY_EXT.keys())
