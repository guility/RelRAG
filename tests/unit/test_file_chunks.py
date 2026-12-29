"""Document-level policies should agree with the parser registry and preserve anchors."""

import io

import pytest
import tiktoken
from docx import Document

from relrag.application.use_cases.document.file_chunks import MODES, FileProfile, file_chunks
from relrag.domain.value_objects import SourceSegment
from relrag.infrastructure.document_parsers.registry import parse_file, supported_extensions


def test_every_parser_extension_can_be_configured():
    assert sorted(MODES) == supported_extensions()
    assert all(len(modes) >= 2 for modes in MODES.values())


def split(filename, content, mode, **options):
    doc = parse_file(content, filename)
    profile = FileProfile(filename.rsplit(".", 1)[1], mode, 1000, **options)
    return file_chunks(doc.text, doc.source_segments, profile)


def test_json_respects_strings_and_nesting():
    data = b'[{"a": [1,2], "x":"a,b"}, {"b": 4}]'
    out, _ = split("a.json", data, "items")
    assert len(out) == 2 and "a,b" in out[0] and out[1] == '{"b": 4}]'


def test_html_heading_boundaries_use_element_levels():
    chunks, locs = split(
        "a.html", b"<p>pre</p><h1>A</h1><p>text</p><h3>B</h3><h2>A</h2>next", "headings"
    )
    assert chunks == ["pre", "A\ntext\nB", "A\nnext"]
    assert locs[2]["occurrence"] == 2


def test_word_heading_styles_keep_paragraph_numbers():
    doc = Document()
    doc.add_heading("A", 1)
    doc.add_paragraph("Intro")
    doc.add_heading("B", 3)
    doc.add_heading("C", 2)
    data = io.BytesIO()
    doc.save(data)
    parts, locs = split("a.docx", data.getvalue(), "headings")
    assert parts == ["A\n\nIntro\n\nB", "C"]
    assert [loc["paragraph"] for loc in locs] == [1, 4]


def test_sparse_rows_include_all_referenced_columns():
    parts, locs = split("a.csv", b",,x\na,,,b\ny", "rows", group_size=3)
    assert parts == ["CSV!A1:D3\nx\na b\ny"]
    assert locs[0]["range"] == "A1:D3"


def test_spreadsheet_limit_includes_prefix_and_groups_never_cross_sheets():
    parts, locs = split("a.csv", b"a,b\nc,d\ne,f", "rows", group_size=2)
    assert parts == ["CSV!A1:B2\na b\nc d", "CSV!A3:B3\ne f"]
    assert locs[0]["range"] == "A1:B2"
    segments = [
        SourceSegment(
            i * 2, i * 2 + 1, {"type": "spreadsheet_range", "sheet": title, "range": "A1:A1"}
        )
        for i, title in enumerate(["x", "y"])
    ]
    out, _ = file_chunks("a\nb", segments, FileProfile("xlsx", "sheet", 1000))
    assert out == ["x!A1:A1\na", "y!A1:A1\nb"]


@pytest.mark.parametrize(
    "extension,mode,location",
    [
        ("pdf", "pages", {"type": "pdf_page", "page": 1}),
        ("pptx", "slides", {"type": "pptx_slide", "slide": 1}),
        ("png", "regions", {"type": "image_region", "frame": 1}),
        ("zip", "members", {"type": "text_block", "member": "a.md"}),
        ("xlsx", "rows", {"type": "spreadsheet_range", "sheet": "Лист", "range": "A1:B1"}),
    ],
)
def test_source_units_have_strict_token_cap(extension, mode, location):
    text = "mixed 中文 пример " * 160
    parts, locs = file_chunks(
        text, [SourceSegment(0, len(text), location)], FileProfile(extension, mode, 64)
    )
    assert len(parts) > 2 and all(loc == location for loc in locs)
    assert all(
        len(tiktoken.get_encoding("cl100k_base").encode_ordinary(chunk)) <= 64 for chunk in parts
    )


def test_rejects_invalid_boundary_for_type():
    with pytest.raises(ValueError):
        FileProfile("pdf", "rows", 1000)
