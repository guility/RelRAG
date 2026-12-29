"""Parser for .xlsx (Excel)."""

import io
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.utils.exceptions import InvalidFileException
from openpyxl.worksheet.worksheet import Worksheet

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult, join_source_parts
from relrag.infrastructure.document_parsers.metadata_keys import (
    normalize_value_for_storage,
)
from relrag.infrastructure.document_parsers.vision import ImageReader


def _rows(sheet: Any, images: ImageReader | None) -> Iterator[tuple[int, list[tuple[int, str]]]]:
    if images and isinstance(sheet, Worksheet):
        # In normal mode iter_rows materializes even missing cells on sparse sheets.
        rows: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for (number, column), cell in sheet._cells.items():
            if cell.value is not None and (value := str(cell.value).strip()):
                rows[number].append((column, value))
        for picture in sheet._images:
            anchor = getattr(picture.anchor, "_from", None)
            row, col = (anchor.row + 1, anchor.col + 1) if anchor else (1, 1)
            rows[row].append((col, images.describe(picture._data())))
        for number in sorted(rows):
            yield number, sorted(rows[number], key=lambda item: item[0])
        return
    for number, cells in enumerate(sheet.iter_rows(values_only=True), start=1):
        values = [(column, str(value).strip()) for column, value in enumerate(cells, 1)
                  if value is not None and str(value).strip()]
        if values:
            yield number, values


def parse_xlsx(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    """Extract text from all cells and basic metadata from .xlsx."""
    try:
        # Openpyxl omits drawing anchors in streaming mode. Keep large data-only sheets streaming.
        read_only = True
        if images:
            with ZipFile(io.BytesIO(data)) as archive:
                read_only = not any(name.startswith("xl/drawings/") for name in archive.namelist())
        wb = load_workbook(io.BytesIO(data), read_only=read_only, data_only=True)
    except (InvalidFileException, BadZipFile) as e:
        raise ValueError(f"Invalid or corrupted xlsx file: {e}") from e
    parts: list[tuple[str, dict[str, object]]] = []
    for sheet in wb.worksheets:
        for row_number, populated in _rows(sheet, images):
            cells = [value for _, value in populated]
            if cells:
                first_column = get_column_letter(populated[0][0])
                last_column = get_column_letter(populated[-1][0])
                parts.append(
                    (
                        " ".join(cells),
                        {
                            "version": 1,
                            "type": "spreadsheet_range",
                            "sheet": sheet.title,
                            "range": f"{first_column}{row_number}:{last_column}{row_number}",
                        },
                    )
                )
    text, source_segments = join_source_parts(parts, separator="\n")
    if not text:
        text = " "
    properties: dict[str, tuple[str, PropertyType]] = {}
    cp = wb.properties
    if cp.creator:
        properties["author"] = (normalize_value_for_storage(cp.creator), PropertyType.STRING)
    if cp.created:
        properties["created_date"] = (cp.created.isoformat(), PropertyType.DATE)
    if cp.modified:
        properties["modified_date"] = (cp.modified.isoformat(), PropertyType.DATE)
    if cp.title:
        properties["title"] = (normalize_value_for_storage(cp.title), PropertyType.STRING)
    if filename:
        p = Path(filename)
        properties["source_file_name"] = (normalize_value_for_storage(p.name), PropertyType.STRING)
        properties["source_file_type"] = (normalize_value_for_storage("xlsx"), PropertyType.STRING)
    wb.close()
    return ParseResult(text=text, properties=properties, source_segments=source_segments)
