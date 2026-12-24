"""Parser for plain text, markdown, CSV, TSV."""

import csv
import io
from pathlib import Path

from openpyxl.utils import get_column_letter

from relrag.domain.value_objects import PropertyType, SourceSegment
from relrag.infrastructure.document_parsers.base import ParseResult
from relrag.infrastructure.document_parsers.metadata_keys import (
    normalize_value_for_storage,
)


def parse_text(data: bytes, filename: str | None = None) -> ParseResult:
    """Treat as UTF-8 text. No metadata except source_file_name/type."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = data.decode("cp1251")
        except UnicodeDecodeError:
            text = data.decode("utf-8", errors="replace")
    properties: dict[str, tuple[str, PropertyType]] = {}
    if filename:
        p = Path(filename)
        properties["source_file_name"] = (normalize_value_for_storage(p.name), PropertyType.STRING)
        if p.suffix:
            properties["source_file_type"] = (normalize_value_for_storage(p.suffix.lstrip(".").lower()), PropertyType.STRING)
    return ParseResult(text=text, properties=properties)


def parse_csv_tsv(data: bytes, filename: str | None = None, delimiter: str = ",") -> ParseResult:
    """Parse CSV or TSV: concatenate cell text with newlines."""
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError:
        decoded = data.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(decoded), delimiter=delimiter)
    rows = list(reader)
    lines: list[str] = []
    source_segments: list[SourceSegment] = []
    offset = 0
    for row_number, row in enumerate(rows, start=1):
        populated = [
            (column_number, cell.strip())
            for column_number, cell in enumerate(row, start=1)
            if cell.strip()
        ]
        line = " ".join(cell for _, cell in populated)
        lines.append(line)
        if populated:
            source_segments.append(
                SourceSegment(
                    start=offset,
                    end=offset + len(line),
                    location={
                        "version": 1,
                        "type": "spreadsheet_range",
                        "sheet": "CSV",
                        "range": (
                            f"{get_column_letter(populated[0][0])}{row_number}:"
                            f"{get_column_letter(populated[-1][0])}{row_number}"
                        ),
                    },
                )
            )
        offset += len(line) + 1
    text = "\n".join(lines)
    properties: dict[str, tuple[str, PropertyType]] = {}
    if filename:
        p = Path(filename)
        properties["source_file_name"] = (normalize_value_for_storage(p.name), PropertyType.STRING)
        properties["source_file_type"] = (normalize_value_for_storage("csv" if delimiter == "," else "tsv"), PropertyType.STRING)
    return ParseResult(text=text, properties=properties, source_segments=source_segments)


def parse_txt(data: bytes, filename: str | None = None) -> ParseResult:
    """Plain text (.txt)."""
    return parse_text(data, filename)


def parse_md(data: bytes, filename: str | None = None) -> ParseResult:
    """Markdown (.md) - store as-is, no extra metadata."""
    return parse_text(data, filename)


def parse_csv(data: bytes, filename: str | None = None) -> ParseResult:
    """CSV."""
    return parse_csv_tsv(data, filename, delimiter=",")


def parse_tsv(data: bytes, filename: str | None = None) -> ParseResult:
    """TSV."""
    return parse_csv_tsv(data, filename, delimiter="\t")
