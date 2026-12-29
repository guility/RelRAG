"""Parser for plain text, markdown, JSON, CSV, TSV."""

import csv
import io
import json
import threading
from pathlib import Path

from openpyxl.utils import get_column_letter

from relrag.domain.value_objects import PropertyType, SourceSegment
from relrag.infrastructure.document_parsers.base import ParseResult
from relrag.infrastructure.document_parsers.inline_images import markdown_images, replace_data
from relrag.infrastructure.document_parsers.metadata_keys import (
    normalize_value_for_storage,
)
from relrag.infrastructure.document_parsers.vision import ImageReader

_CSV_LOCK = threading.Lock()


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


def parse_csv_tsv(data: bytes, filename: str | None = None, delimiter: str = ",", *, images: ImageReader | None = None) -> ParseResult:
    """Parse CSV or TSV: concatenate cell text with newlines."""
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError:
        decoded = data.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(decoded), delimiter=delimiter)
    # The stdlib's 128 KiB default truncates typical screenshots. Its limit is process-wide.
    with _CSV_LOCK:
        previous = csv.field_size_limit()
        try:
            if images:
                csv.field_size_limit(max(previous, 24 * 1024**2))
            rows = list(reader)
        except csv.Error as exc:
            raise ValueError("Invalid or oversized CSV/TSV field") from exc
        finally:
            csv.field_size_limit(previous)
    lines: list[str] = []
    source_segments: list[SourceSegment] = []
    offset = 0
    for row_number, row in enumerate(rows, start=1):
        populated = [
            (column_number, cell.strip())
            for column_number, cell in enumerate(row, start=1)
            if cell.strip()
        ]
        line = " ".join(replace_data(cell, images) if images else cell for _, cell in populated)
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


def parse_txt(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    return parse_md(data, filename, images=images)


def parse_md(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    result = parse_text(data, filename)
    if images:
        original = result.text
        result.text = markdown_images(original, images)
        if original != result.text:
            # Reference definitions disappear from the index. The viewer still counts
            # each non-empty original line. Substitution preserves physical newlines.
            ordinal = block = 0
            for raw, line in zip(original.splitlines(), result.text.splitlines(), strict=False):
                if raw.strip():
                    ordinal += 1
                if line.strip():
                    block += 1
                    if ordinal != block:
                        result.block_locations[block] = {"block": ordinal}
    return result


def _json_images(value: object, images: ImageReader) -> object:
    if isinstance(value, dict):
        return {key: _json_images(child, images) for key, child in value.items()}
    if isinstance(value, list):
        return [_json_images(child, images) for child in value]
    return replace_data(value, images) if isinstance(value, str) else value


def _check_json_depth(value: object, depth: int = 0) -> None:
    if isinstance(value, (list, dict)):
        if depth >= 64:
            raise ValueError("JSON exceeds the nesting limit")
        for item in value.values() if isinstance(value, dict) else value:
            _check_json_depth(item, depth + 1)


def parse_json(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    """Validate JSON and expose escaped Unicode words to lexical and vector search."""
    if len(data) > 8 * 1024**2:
        raise ValueError("JSON file exceeds the size limit")
    try:
        value = json.loads(data.decode("utf-8-sig"))
        _check_json_depth(value)
        if images:
            value = _json_images(value, images)
        rendered = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid UTF-8 JSON document") from exc
    return parse_text(rendered, filename)


def parse_csv(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    """CSV."""
    return parse_csv_tsv(data, filename, delimiter=",", images=images)


def parse_tsv(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    """TSV."""
    return parse_csv_tsv(data, filename, delimiter="\t", images=images)
