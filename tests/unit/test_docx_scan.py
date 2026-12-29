"""A scan in Word must contribute its text at the containing paragraph."""

import io

import pytest
from docx import Document
from PIL import Image

from relrag.infrastructure.document_parsers import image_parser
from relrag.infrastructure.document_parsers.docx_parser import parse_docx


def _word(*, caption: str = "", copies: int = 1) -> bytes:
    doc = Document()
    doc.add_paragraph(caption)
    image = io.BytesIO()
    Image.new("RGB", (300, 500)).save(image, "PNG")
    for _ in range(copies):
        doc.add_picture(image)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def test_docx_scan_uses_image_ocr_and_retains_paragraph(monkeypatch):
    from types import SimpleNamespace

    calls = []

    def recognize(image):
        calls.append(image.shape)
        return SimpleNamespace(txts=["Scanned heading", "second line"])

    monkeypatch.setattr(image_parser, "_get_ocr_engine", lambda: recognize)
    parsed = parse_docx(_word(copies=2), "scan.docx")
    assert calls == [(500, 300, 3)]
    assert parsed.text == "Scanned heading\nsecond line"
    assert parsed.source_segments[0].location == {
        "version": 1, "type": "docx_paragraph", "paragraph": 2, "ocr": True,
    }
    assert parsed.properties["source_file_type"][0] == "docx"


def test_docx_with_text_does_not_run_ocr(monkeypatch):
    monkeypatch.setattr(image_parser, "_get_ocr_engine", lambda: pytest.fail("unexpected OCR"))
    assert parse_docx(_word(caption="Typed text")).text == "Typed text"


def test_undetected_image_text_preserves_empty_paragraph(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(image_parser, "_get_ocr_engine", lambda: lambda image: SimpleNamespace(txts=[]))
    assert parse_docx(_word()).text == " "


def test_docx_ocr_pixel_limit_before_decode(monkeypatch):
    from relrag.infrastructure.document_parsers import docx_parser

    monkeypatch.setattr(docx_parser, "_MAX_SCAN_PIXELS", 100)
    monkeypatch.setattr(image_parser, "_get_ocr_engine", lambda: pytest.fail("unexpected OCR"))
    with pytest.raises(ValueError, match="pixel limit"):
        parse_docx(_word())
