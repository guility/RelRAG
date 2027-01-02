"""Regression coverage for legacy office, email, FictionBook, and image files."""

import io
import re
import shutil
import subprocess
import sys
from email.message import EmailMessage
from pathlib import Path
from types import ModuleType

import pytest
from docx import Document
from openpyxl import Workbook
from PIL import Image

from relrag.infrastructure.document_parsers import image_parser
from relrag.infrastructure.document_parsers.registry import parse_file, supported_extensions


def _libreoffice_convert(source: Path, output_ext: str, output_dir: Path) -> Path:
    converter = shutil.which("soffice") or shutil.which("libreoffice")
    if not converter:
        pytest.skip("LibreOffice is not installed in this test environment")
    output_dir.mkdir()
    subprocess.run(
        [
            converter,
            "--headless",
            "--nologo",
            "--nodefault",
            "--nofirststartwizard",
            f"-env:UserInstallation={(output_dir / 'profile').as_uri()}",
            "--convert-to",
            output_ext,
            "--outdir",
            str(output_dir),
            str(source),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    return output_dir / f"{source.stem}.{output_ext}"


@pytest.mark.parametrize(
    ("source_ext", "target_ext", "expected_text"),
    [
        ("doc", "docx", "Legacy Word text survives conversion."),
        ("xls", "xlsx", "Legacy spreadsheet value"),
    ],
)
def test_legacy_office_files_are_converted_for_indexing_and_keep_original_metadata(
    tmp_path: Path,
    source_ext: str,
    target_ext: str,
    expected_text: str,
) -> None:
    if not (shutil.which("soffice") or shutil.which("libreoffice")):
        pytest.skip("LibreOffice is not installed in this test environment")

    if source_ext == "doc":
        document = Document()
        document.add_paragraph(expected_text)
        proxy = tmp_path / "source.docx"
        document.save(proxy)
    else:
        workbook = Workbook()
        workbook.active["A1"] = expected_text
        proxy = tmp_path / "source.xlsx"
        workbook.save(proxy)

    source_path = _libreoffice_convert(proxy, source_ext, tmp_path / "legacy")
    original = source_path.read_bytes()
    result = parse_file(original, filename=f"uploaded.{source_ext}")

    assert expected_text in result.text
    assert result.properties["source_file_name"][0] == f"uploaded.{source_ext}"
    assert result.properties["source_file_type"][0] == source_ext
    assert source_path.read_bytes() == original


def test_eml_extracts_headers_and_plain_body_but_not_attachment() -> None:
    message = EmailMessage()
    message["Subject"] = "Meeting notes"
    message["From"] = "Alice <alice@example.test>"
    message["To"] = "Bob <bob@example.test>"
    message["Date"] = "Mon, 21 Dec 2026 10:00:00 +0000"
    message.set_content("The release review is on Tuesday.")
    message.add_attachment(
        b"secret attachment text", maintype="text", subtype="plain", filename="private.txt"
    )

    result = parse_file(message.as_bytes(), filename="review.eml")

    assert "Subject: Meeting notes" in result.text
    assert "The release review is on Tuesday." in result.text
    assert "secret attachment text" not in result.text
    assert result.properties["title"][0] == "Meeting notes"
    assert result.properties["author"][0] == "Alice <alice@example.test>"
    assert result.properties["source_file_type"][0] == "eml"


def test_eml_uses_html_body_when_plain_text_is_missing() -> None:
    raw = (
        b"Subject: HTML note\r\nContent-Type: text/html; charset=utf-8\r\n"
        b"Content-Transfer-Encoding: 8bit\r\n\r\n<h1>Launch</h1><p>Start at 09:00.</p>"
    )

    result = parse_file(raw, filename="note.eml")

    assert "Launch" in result.text
    assert "Start at 09:00." in result.text
    assert "<p>" not in result.text


def test_fb2_rejects_doctype_before_extracting_text() -> None:
    data = (
        b'<!DOCTYPE FictionBook [<!ENTITY item "not part of the book">]>'
        b'<FictionBook><body><p>&item;</p></body></FictionBook>'
    )
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_file(data, filename="book.fb2")


def test_fb2_extracts_text_metadata_and_ignores_embedded_binary() -> None:
    data = b"""<?xml version="1.0" encoding="utf-8"?>
    <FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0">
      <description><title-info>
        <genre>prose</genre><author><first-name>Ivan</first-name><last-name>Petrov</last-name></author>
        <book-title>Example book</book-title><lang>ru</lang>
      </title-info></description>
      <body><section><title><p>Chapter one</p></title>
        <p>Searchable story text.</p><poem><stanza><v>Verse line.</v></stanza></poem>
      </section></body><binary id="cover.jpg" content-type="image/jpeg">QUJDREVGRw==</binary>
    </FictionBook>"""

    result = parse_file(data, filename="book.fb2")

    assert "Chapter one" in result.text
    assert "Searchable story text." in result.text
    assert "Verse line." in result.text
    assert "QUJDREVGRw==" not in result.text
    assert result.properties["title"][0] == "Example book"
    assert result.properties["author"][0] == "Ivan Petrov"
    assert result.properties["language"][0] == "ru"
    assert result.properties["source_file_type"][0] == "fb2"


def test_standalone_image_uses_rapidocr_result(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResult:
        txts = ["Invoice 8472", "Total 120.50"]

    class FakeOCR:
        def __call__(self, image: object) -> FakeResult:
            assert image is not None
            return FakeResult()

    numpy = ModuleType("numpy")
    numpy.asarray = lambda image: image  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "numpy", numpy)
    monkeypatch.setattr(image_parser, "_OCR_ENGINE", FakeOCR())

    image_bytes = io.BytesIO()
    Image.new("RGB", (24, 24), color="white").save(image_bytes, format="PNG")
    result = parse_file(image_bytes.getvalue(), filename="invoice.png")

    assert result.text == "Invoice 8472\nTotal 120.50"
    assert result.properties["source_file_type"][0] == "png"


def test_supported_extensions_include_requested_file_types() -> None:
    assert {"doc", "xls", "eml", "fb2", "png", "jpg", "jpeg", "tiff", "webp"}.issubset(
        supported_extensions()
    )


def test_document_upload_form_accepts_every_registered_extension() -> None:
    frontend = Path(__file__).parents[2] / "frontend" / "document.html"
    markup = frontend.read_text(encoding="utf-8")
    match = re.search(r'<input[^>]*id="fileInput"[^>]*accept="([^"]+)"', markup)

    assert match is not None
    accepted = {item.strip().lstrip(".") for item in match.group(1).split(",")}
    assert set(supported_extensions()).issubset(accepted)
