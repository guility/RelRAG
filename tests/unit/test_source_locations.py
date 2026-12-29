"""Regression tests for parser coordinates retained by indexed chunks."""

from pathlib import Path
from types import SimpleNamespace

from docx import Document
from openpyxl import Workbook
from pptx import Presentation
from pptx.util import Inches

from relrag.application.use_cases.document.source_locations import map_chunk_locations
from relrag.domain.value_objects import SourceSegment
from relrag.infrastructure.document_parsers import pdf_parser
from relrag.infrastructure.document_parsers.registry import parse_file


def test_chunk_locations_follow_the_source_segment_of_each_chunk() -> None:
    text = "The first page has its own text.\n\nThe next page has a different section."
    split = text.index("The next")
    segments = [
        SourceSegment(0, split - 2, {"version": 1, "type": "pdf_page", "page": 1}),
        SourceSegment(split, len(text), {"version": 1, "type": "pdf_page", "page": 2}),
    ]

    assert map_chunk_locations(
        text,
        ["The first page has its own text.", "The next page has a different section."],
        segments,
    ) == [
        {"version": 1, "type": "pdf_page", "page": 1},
        {"version": 1, "type": "pdf_page", "page": 2},
    ]


def test_overlapping_repeated_chunks_advance_by_the_chunk_stride() -> None:
    text = "x" * 20
    segments = [
        SourceSegment(0, 10, {"version": 1, "type": "pdf_page", "page": 1}),
        SourceSegment(10, len(text), {"version": 1, "type": "pdf_page", "page": 2}),
    ]

    locations = map_chunk_locations(text, ["xxxx"] * 6, segments, chunk_overlap=2)

    assert locations == [
        {"version": 1, "type": "pdf_page", "page": 1},
        {"version": 1, "type": "pdf_page", "page": 1},
        {"version": 1, "type": "pdf_page", "page": 1},
        {"version": 1, "type": "pdf_page", "page": 1},
        {"version": 1, "type": "pdf_page", "page": 1},
        {"version": 1, "type": "pdf_page", "page": 2},
    ]


def test_pdf_parser_records_one_based_page_locations(monkeypatch) -> None:
    class FakeReader:
        metadata = None
        pages = [
            SimpleNamespace(extract_text=lambda: "First page passage."),
            SimpleNamespace(extract_text=lambda: "Second page passage."),
        ]

    monkeypatch.setattr(pdf_parser, "PdfReader", lambda _data: FakeReader())
    result = pdf_parser.parse_pdf(b"not needed by fake reader", "source.pdf")

    assert result.source_segments[0].location == {
        "version": 1,
        "type": "pdf_page",
        "page": 1,
    }
    assert result.source_segments[1].location == {
        "version": 1,
        "type": "pdf_page",
        "page": 2,
    }


def test_pdf_nul_is_safe_for_jsonb_and_preserves_citation_pages() -> None:
    import json
    from io import BytesIO

    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    from relrag.application.use_cases.document.source_locations import anchored_chunks
    from relrag.infrastructure.s3_ingestion.extraction import snapshot

    writer = PdfWriter()
    writer.add_metadata({"/Title": "Статус\x00ИИ"})
    # pypdf 7 ignores text operators until a font has been selected.
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
        NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
    })
    for text in (b"first\x00page", b"\x00", b"last page"):
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 72 720 Td (" + text + b") Tj ET")
        page[NameObject("/Contents")] = stream
    pdf = BytesIO()
    writer.write(pdf)
    assert PdfReader(pdf).pages[0].extract_text() == "first\x00page"

    result = parse_file(pdf.getvalue(), filename="sample.pdf")

    assert r"\u0000" not in json.dumps(snapshot(result))
    assert result.properties["title"][0] == "Статус ИИ"
    assert result.text == "first page\n\nlast page"
    chunks, locations = anchored_chunks(result.text, result.source_segments, str.splitlines)
    assert chunks == ["first page", "last page"]
    assert locations == [
        {"version": 1, "type": "pdf_page", "page": 1},
        {"version": 1, "type": "pdf_page", "page": 3},
    ]
    assert result.preview is None  # PDF previews use the original S3 object.


def test_pptx_parser_records_slide_locations() -> None:
    presentation = Presentation()
    for passage in ("First slide passage.", "Second slide passage."):
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        shape = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(5), Inches(1))
        shape.text = passage
    from io import BytesIO

    data = BytesIO()
    presentation.save(data)

    result = parse_file(data.getvalue(), filename="source.pptx")

    assert [segment.location for segment in result.source_segments] == [
        {"version": 1, "type": "pptx_slide", "slide": 1},
        {"version": 1, "type": "pptx_slide", "slide": 2},
    ]


def test_xlsx_parser_records_sheet_and_cell_range() -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Study notes"
    sheet["A3"] = "Patient"
    sheet["C3"] = "Outcome"
    sheet["A4"] = "Group A"
    sheet["C4"] = "Improved"
    from io import BytesIO

    data = BytesIO()
    workbook.save(data)

    result = parse_file(data.getvalue(), filename="source.xlsx")

    assert [segment.location for segment in result.source_segments] == [
        {
            "version": 1,
            "type": "spreadsheet_range",
            "sheet": "Study notes",
            "range": "A3:C3",
        },
        {
            "version": 1,
            "type": "spreadsheet_range",
            "sheet": "Study notes",
            "range": "A4:C4",
        },
    ]


def test_csv_parser_records_cell_ranges() -> None:
    result = parse_file(b"Name,,Outcome\nGroup A,,Improved\n", filename="source.csv")

    assert [segment.location for segment in result.source_segments] == [
        {
            "version": 1,
            "type": "spreadsheet_range",
            "sheet": "CSV",
            "range": "A1:C1",
        },
        {
            "version": 1,
            "type": "spreadsheet_range",
            "sheet": "CSV",
            "range": "A2:C2",
        },
    ]


def test_docx_parser_records_paragraph_and_table_row_locations(tmp_path: Path) -> None:
    document = Document()
    document.add_paragraph("First paragraph passage.")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "First cell"
    table.cell(0, 1).text = "Second cell"
    document.add_paragraph("Last paragraph passage.")
    path = tmp_path / "source.docx"
    document.save(path)

    result = parse_file(path.read_bytes(), filename=path.name)

    assert [segment.location for segment in result.source_segments] == [
        {"version": 1, "type": "docx_paragraph", "paragraph": 1},
        {"version": 1, "type": "docx_table_row", "row": 1},
        {"version": 1, "type": "docx_paragraph", "paragraph": 2},
    ]
