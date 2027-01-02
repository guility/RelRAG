"""Files reaching the indexer retain the position and text of their images."""

import base64
import io
import json

import httpx
import pytest
from PIL import Image

from relrag.config import get_settings
from relrag.infrastructure.document_parsers import parse_file


@pytest.fixture
def png():
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), "blue").save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def uri(png):
    return "data:image/png;base64," + base64.b64encode(png).decode()


@pytest.fixture
def gateway(monkeypatch):
    monkeypatch.setenv("VISION_MODEL", "test-vision")
    monkeypatch.setenv("VISION_API_BASE", "https://test.invalid/litellm/v1")
    monkeypatch.setenv("VISION_API_KEY", "test-only")
    get_settings.cache_clear()
    calls = []

    def respond(self, request):
        assert str(request.url) == "https://test.invalid/litellm/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-only"
        body = json.loads(request.content)
        assert body["model"] == "test-vision"
        assert body["cache"] == {"no-cache": True, "no-store": True}
        assert "00:12" not in request.content.decode()
        image = body["messages"][-1]["content"][-1]["image_url"]["url"]
        assert image.startswith("data:image/")
        calls.append(image)
        return httpx.Response(200, json={"choices": [{"message": {"content": "План продаж 42"}}]})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    yield calls
    get_settings.cache_clear()


def test_original_ordinals_survive_reference_definitions(gateway, uri):
    data = f"# Report\n\n[ref]: {uri}\n00:01 Intro\n![plot][ref]\nConclusion\n".encode()
    result = parse_file(data, "report.md")
    assert [s.location["block"] for s in result.source_segments] == [1, 3, 4, 5]
    assert "base64" not in result.text


def test_html_image_ordinal_and_adjacent_timecode(gateway, uri):
    html = f'<img src="https://example.invalid/logo"><p>00:12 Intro</p><p><img src="{uri}"></p>'
    doc = parse_file(html.encode(), "slides.htm")
    picture = doc.source_segments[-1]
    assert picture.location["image_index"] == 2
    assert picture.location["timecode"] == "00:12"
    assert doc.text[picture.start:picture.end].startswith("00:12 [Изображение:")
    assert len(gateway) == 1


@pytest.mark.parametrize("extension", ["txt", "md", "html"])
def test_time_in_every_chunk_and_file_read(gateway, monkeypatch, uri, extension):
    from relrag.application.use_cases.document.file_chunks import FileProfile, file_chunks
    from relrag.application.use_cases.document.source_locations import (
        anchored_chunks,
        passages_in_window,
    )

    caption = " ".join(f"колонка {i}" for i in range(145)) + " QUARTZ 9164"
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request",
        lambda *_: httpx.Response(200, json={"choices": [{"message": {"content": caption}}]}),
    )
    data = f"00:12 Intro\n{uri}\n00:15 Next"
    if extension == "html":
        data = f'<p>00:12 Intro</p><img src="{uri}"><p>00:15 Next</p>'
    parsed = parse_file(data.encode(), f"file.{extension}")
    args = (parsed.text, parsed.source_segments)
    for chunks, loc in (
        anchored_chunks(*args, lambda t: [t[i:i+300] for i in range(0, len(t), 300)]),
        file_chunks(*args, FileProfile(extension, "tokens", 64)),
    ):
        assert len(chunks) > 3
        assert chunks[-1] == "00:15 Next"
        assert all(p.startswith("00:12 ") for p in chunks[1:-1])
        assert all(location["timecode"] == "00:12" for location in loc[1:-1])
        rows = [(str(i), c, location) for i, (c, location) in enumerate(zip(chunks, loc, strict=True))]
        found = list(passages_in_window(parsed.text, rows, parsed.text.index("QUARTZ"), len(parsed.text)))
        assert found[0]["location"]["block"] == 2
        assert found[0]["content"].startswith("00:12 QUARTZ")


def test_mixed_email_keeps_siblings_chooses_one_alternative_and_skips_attached_mail(gateway, png):
    from email.message import EmailMessage

    envelope = EmailMessage()
    envelope.make_mixed()
    for label in ("First", "Second"):
        part = EmailMessage()
        part.set_content("Plain alternative")
        part.add_alternative(f'<p>{label}</p><img src="cid:plot">', subtype="html")
        part.get_payload()[1].add_related(png, maintype="image", subtype="png", cid="<plot>")
        envelope.attach(part)
    note = EmailMessage()
    note.set_content("Last note")
    envelope.attach(note)
    attached = EmailMessage()
    attached.set_content("Hidden attachment")
    envelope.add_attachment(attached)
    text = parse_file(envelope.as_bytes(), "report.eml").text
    assert text.count("План продаж 42") == 2
    assert text.index("First") < text.index("Second") < text.index("Last note")
    assert "Plain alternative" not in text and "Hidden attachment" not in text
    assert len(gateway) == 1


@pytest.mark.parametrize("content,reason", [
    ("partial", "length"), ([], "stop"), ("\x00\n", "stop"),
    ("data:image/png;base64,AA==", "stop"), ("x" * 16385, "stop"),
], ids=["truncated", "not-text", "empty", "data-uri", "oversized"])
def test_reject_invalid_descriptions(gateway, monkeypatch, png, content, reason):
    from relrag.domain.exceptions import VisionUnavailable

    choice = {"message": {"content": content}, "finish_reason": reason}
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request",
        lambda *_: httpx.Response(200, json={"choices": [choice]}),
    )
    with pytest.raises(VisionUnavailable):
        parse_file(png, "slide.png")


def test_bad_transport_is_sanitized(gateway, monkeypatch, png):
    from relrag.domain.exceptions import VisionUnavailable

    def broken(**kwargs):
        raise OSError("sensitive")

    monkeypatch.setattr(httpx, "Client", broken)
    with pytest.raises(VisionUnavailable, match="transport") as err:
        parse_file(png, "slide.png")
    assert "sensitive" not in str(err.value) and not gateway


def test_bad_bytes_and_document_budgets(gateway, png, monkeypatch):
    from contextlib import ExitStack

    from relrag.infrastructure.document_parsers import vision

    with ExitStack() as stack:
        reader = vision.ImageReader(get_settings(), stack)
        for payload in (b"", b"no image here"):
            with pytest.raises(ValueError, match="Invalid"):
                reader.describe(payload)
        caption = reader.describe(png)
        reader.remaining_images = 0
        reader.remaining_chars = len(caption)
        assert reader.describe(png) == caption
        with pytest.raises(ValueError, match="count"):
            reader.describe(png, frame=1)
        with pytest.raises(ValueError, match="description"):
            reader.describe(png)
    monkeypatch.setattr(vision, "_MAX_BYTES", 4)
    for data in ("A" * 9, "////!"):
        with pytest.raises(ValueError):
            vision.decode_image(data)
    assert len(gateway) == 1


def test_remote_missing_and_escaping_paths_never_fetched(gateway, uri):
    from relrag.infrastructure.document_parsers.inline_images import relative_asset

    assert parse_file(b"no picture", "plain.md").text == "no picture"
    for ref in ("//remote", "/root", r"..\secret", "https://test.invalid", "%2e%2e/a"):
        assert relative_asset("index.md", ref) is None
    text = f"![absent][missing]\n![remote](https://test.invalid)\n00:11\n{uri}\n{uri}"
    result = parse_file(text.encode(), "file.md")
    assert result.text.startswith("![absent][missing]\n![remote](https://test.invalid)")
    assert "timecode" not in result.source_segments[-1].location
    assert len(gateway) == 1
    for bad in (b"![broken](data:image/png;base64,!)", b"data:image/png;base64,!"):
        with pytest.raises(ValueError, match="Invalid inline image"):
            parse_file(bad, "file.md")


def test_plain_mail_fallback_and_malformed_parts(gateway, monkeypatch):
    from email.message import EmailMessage
    from email.parser import BytesParser

    envelope = EmailMessage()
    envelope.set_content("Plain alternative")
    envelope.add_alternative("<p>HTML alternative</p>", subtype="html")
    assert parse_file(envelope.as_bytes(), "letter.eml").text == "Plain alternative"
    raw = b"Date: malformed\nContent-Type: text/plain; charset=missing-encoding\n\nVisible"
    result = parse_file(raw, "letter.eml")
    assert "Visible" in result.text and "created_date" not in result.properties
    for data in (b"", b"Content-Type: message/rfc822\n\nSubject: hidden"):
        with pytest.raises(ValueError, match="no searchable"):
            parse_file(data, "invalid.eml")
    assert not gateway

    def invalid(*args):
        raise ValueError("invalid message")

    monkeypatch.setattr(BytesParser, "parsebytes", invalid)
    with pytest.raises(ValueError, match="corrupted EML"):
        parse_file(b"bad mail", "invalid.eml")


def test_only_a_picture_line_inherits_the_previous_time(gateway, uri):
    doc = parse_file(f"00:17 End\nOther topic ![chart]({uri})\n00:19 Title\n{uri}".encode(), "note.md")
    assert "timecode" not in doc.source_segments[1].location
    assert doc.source_segments[3].location["timecode"] == "00:19"


def test_html_neighbouring_images_have_separate_ordinals(gateway, uri):
    doc = parse_file(f'<p>One <img src="{uri}"><img alt="Two" src="{uri}"></p>'.encode(), "report.html")
    assert [s.location.get("image_index") for s in doc.source_segments] == [1, 2]
    assert len(gateway) == 1


@pytest.mark.parametrize(("label", "reference"), [("a", "a"), ("a", " A "), (" A ", "a")])
def test_markdown_reuses_one_screenshot_at_both_timecodes(gateway, uri, label, reference):
    md = f"00:12\n![Экран][{reference}]\n00:25\n![Повтор][a]\n\n[{label}]: {uri}\n"
    result = parse_file(md.encode(), "transcript.md")
    assert result.text.count("План продаж 42") == 2
    assert (
        result.text.index("План продаж")
        < result.text.index("00:25")
        < result.text.rindex("План продаж")
    )
    assert "base64" not in result.text
    assert len(gateway) == 1
    assert [s.location["block"] for s in result.source_segments] == [1, 2, 3, 4]
    assert [result.text[s.start:s.end].split()[0] for s in result.source_segments] == [
        "00:12", "00:12", "00:25", "00:25",
    ]


def test_markdown_screenshot_keeps_adjacent_time_and_original_block(gateway, uri):
    md = (
        f"[00:18:06] Демонстрация экрана\r\n  ![График]({uri})\r\n"
        f"[00:19:37] Обсуждение\n\n![Отдельный рисунок]({uri})\n"
        f"[00:20:10] Текст\n[00:20:15] ![Новый показ]({uri})\n"
        f"Окончание выступления в 00:21:00\n![Вне встречи]({uri})"
    )
    result = parse_file(md.encode(), "transcript.md")
    pictures = {
        s.location["block"]: result.text[s.start:s.end].strip()
        for s in result.source_segments if "План продаж" in result.text[s.start:s.end]
    }
    assert list(pictures) == [2, 4, 6, 8]
    assert pictures[2].startswith("[00:18:06] График ")
    assert pictures[4].startswith("Отдельный рисунок ")
    assert pictures[6].startswith("[00:20:15] Новый показ ")
    assert pictures[8].startswith("Вне встречи ")
    assert len(gateway) == 1


@pytest.mark.parametrize("ext", ["md", "txt", "html", "htm", "json", "csv", "tsv"])
def test_text_carriers_replace_only_image_payload(gateway, uri, ext):
    data = {
        "md": f"before ![Demo]({uri}) after",
        "html": f'before<img alt="Chart" src="{uri}">after',
        "htm": f'before<img src="{uri}">after',
        "json": json.dumps({"value": ["before", uri, "after"]}),
        "csv": f'before,"{uri}",after',
        "tsv": f"before\t{uri}\tafter",
    }.get(ext, f"before {uri} after")
    result = parse_file(data.encode(), f"note.{ext}")
    assert "base64" not in result.text
    assert (
        result.text.index("before") < result.text.index("План продаж") < result.text.index("after")
    )
    assert result.source_segments
    if ext == "json":
        assert "План продаж" in json.loads(result.text)["value"][1]


@pytest.mark.parametrize("ext", ["png", "jpg", "jpeg", "webp", "gif", "tiff", "tif", "bmp"])
def test_image_without_printed_text_is_searchable(gateway, ext):
    out = io.BytesIO()
    kind = {"jpg": "jpeg", "tif": "tiff"}.get(ext, ext)
    Image.new("RGB", (64, 40), "blue").save(out, kind)
    result = parse_file(out.getvalue(), f"chart.{ext}")
    assert "План продаж" in result.text
    assert result.source_segments[0].location["type"] == "image_region"
    assert bool(result.preview) == (kind == "tiff")


def test_html_allows_only_embedded_images_and_ignores_scripts(gateway, uri):
    data = f'<img src="file:///etc/test"><img alt="label" src="https://example.test/pixel"><script><img src="{uri}"></script>'
    assert parse_file(data.encode(), "doc.html").text == "label"
    assert not gateway


def test_word_mixed_paragraph_and_table(gateway, png):
    from docx import Document

    doc = Document()
    paragraph = doc.add_paragraph("before")
    paragraph.add_run().add_picture(io.BytesIO(png))
    paragraph.add_run("after")
    doc.add_table(1, 1).cell(0, 0).paragraphs[0].add_run().add_picture(io.BytesIO(png))
    out = io.BytesIO()
    doc.save(out)
    result = parse_file(out.getvalue(), "note.docx")
    assert result.text.count("План продаж") == 2
    assert (
        result.text.index("before") < result.text.index("План продаж") < result.text.index("after")
    )
    assert result.source_segments[0].location["image"] is True
    assert [s.location["type"] for s in result.source_segments] == [
        "docx_paragraph",
        "docx_table_row",
    ]
    assert len(gateway) == 1


def test_slides_retain_grouped_picture_in_presentation_order(gateway, png):
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.shapes.add_textbox(0, 0, Inches(3), Inches(1)).text = "before"
    slide.shapes.add_group_shape().shapes.add_picture(io.BytesIO(png), 0, Inches(1))
    slide.shapes.add_textbox(0, Inches(2), Inches(3), Inches(1)).text = "after"
    out = io.BytesIO()
    prs.save(out)
    result = parse_file(out.getvalue(), "deck.pptx")
    assert (
        result.text.index("before") < result.text.index("План продаж") < result.text.index("after")
    )
    assert result.source_segments[0].location["slide"] == 1


def test_sheet_places_images_on_empty_row_and_after_last_cell(gateway, png):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as SheetImage

    book = Workbook()
    sheet = book.active
    sheet["B1"] = "before"
    sheet["A3"] = "after"
    sheet.add_image(SheetImage(io.BytesIO(png)), "C2")
    sheet.add_image(SheetImage(io.BytesIO(png)), "D8")
    out = io.BytesIO()
    book.save(out)
    result = parse_file(out.getvalue(), "stats.xlsx")
    assert (
        result.text.index("before") < result.text.index("План продаж") < result.text.index("after")
    )
    assert result.text.rindex("План продаж") > result.text.index("after")
    assert [s.location["range"] for s in result.source_segments] == [
        "B1:B1",
        "C2:C2",
        "A3:A3",
        "D8:D8",
    ]


def test_epub_resolves_book_local_images(gateway, png):
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("vision")
    book.set_title("Report")
    book.set_language("en")
    chapter = epub.EpubHtml(title="Chapter", file_name="parts/one.xhtml")
    chapter.content = '<p>before<img alt="Slide" src="../pics/test.png"/>after</p>'
    book.add_item(chapter)
    book.add_item(
        epub.EpubItem(uid="pic", file_name="pics/test.png", media_type="image/png", content=png)
    )
    book.add_item(epub.EpubNcx())
    book.spine = [chapter]
    out = io.BytesIO()
    epub.write_epub(out, book)
    result = parse_file(out.getvalue(), "report.epub")
    assert (
        result.text.index("before") < result.text.index("План продаж") < result.text.index("after")
    )
    assert result.preview and "План продаж" in result.preview.decode()


def test_fb2_binary_by_id_with_preserved_tail(gateway, png):
    b64 = base64.b64encode(png).decode()
    raw = f"""<FictionBook xmlns:l="http://www.w3.org/1999/xlink">
      <body><section><p>before<image l:href="#pic"/>after</p><image l:href="#pic"/></section></body>
      <binary id="pic" content-type="image/png">{b64}</binary></FictionBook>"""
    result = parse_file(raw.encode(), "report.fb2")
    assert (
        result.text.index("before") < result.text.index("План продаж") < result.text.index("after")
    )
    assert result.text.count("План продаж") == 2
    assert b64 not in result.text


def test_mail_prefers_related_html_to_text_alternative(gateway, png):
    from email.message import EmailMessage

    message = EmailMessage()
    message["Subject"] = "Graph"
    message.set_content("plain alternative")
    message.add_alternative('before<img src="cid:plot">after', subtype="html")
    message.get_payload()[1].add_related(png, maintype="image", subtype="png", cid="<plot>")
    message.add_attachment(b"private", maintype="text", subtype="plain", filename="file.txt")
    result = parse_file(message.as_bytes(), "report.eml")
    assert (
        result.text.index("before") < result.text.index("План продаж") < result.text.index("after")
    )
    assert "plain alternative" not in result.text and "private" not in result.text


def test_zip_resolves_only_local_references_and_keeps_markdown_member(gateway, png, uri):
    from zipfile import ZipFile

    out = io.BytesIO()
    with ZipFile(out, "w") as archive:
        archive.writestr(
            "notes/report.md", f"before ![Slide](../pics/test.png) after ![Repeat]({uri})"
        )
        archive.writestr("pics/test.png", png)
    result = parse_file(out.getvalue(), "report.zip")
    assert (
        result.text.index("before") < result.text.index("План продаж") < result.text.index("after")
    )
    assert result.text.count("План продаж") == 2
    assert result.source_segments[0].location["member"] == "notes/report.md"
    assert len(gateway) == 1


def test_pdf_only_drawn_images_in_page_content_order(gateway):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    page = writer.add_blank_page(width=200, height=200)
    picture = DecodedStreamObject()
    picture.set_data(b"\x00\x00\xff" * 64 * 32)
    picture.update(
        {
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(64),
            NameObject("/Height"): NumberObject(32),
            NameObject("/ColorSpace"): NameObject("/DeviceRGB"),
            NameObject("/BitsPerComponent"): NumberObject(8),
        }
    )
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/XObject"): DictionaryObject(
                {NameObject("/Pic"): writer._add_object(picture)}
            ),
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)}),
        }
    )
    stream = DecodedStreamObject()
    stream.set_data(
        b"BT /F1 12 Tf 5 180 Td (before) Tj ET\nq 64 0 0 32 5 100 cm /Pic Do Q\n"
        b"BT /F1 12 Tf 5 20 Td (after) Tj ET"
    )
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    result = parse_file(buf.getvalue(), "report.pdf")
    assert (
        result.text.index("before") < result.text.index("План продаж") < result.text.index("after")
    )
    assert result.source_segments[0].location == {"version": 1, "type": "pdf_page", "page": 2}


@pytest.mark.parametrize("status", [302, 401, 429, 503, 200])
def test_gateway_errors_are_sanitized_without_retry_or_partial_index(
    gateway, monkeypatch, status, uri
):
    from relrag.infrastructure.document_parsers.vision import VisionUnavailable

    def fail(self, request):
        gateway.append(request.url.host)
        return httpx.Response(
            status,
            headers={"location": "https://other.invalid"},
            json={"error": "sensitive-error", "choices": []},
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fail)
    with pytest.raises(VisionUnavailable) as error:
        parse_file(f"before ![x]({uri}) after".encode(), "file.md")
    assert gateway == ["test.invalid"]
    assert not any(s in str(error.value) for s in ["sensitive-error", "test-only", "base64"])


def test_model_scopes_staged_extraction_version(gateway, monkeypatch, uri):
    from relrag.infrastructure.s3_ingestion.extraction import snapshot

    result = parse_file(uri.encode(), "s.txt")
    version = snapshot(result)["version"]
    monkeypatch.setenv("VISION_MODEL", "another-model")
    get_settings.cache_clear()
    assert snapshot(result)["version"] != version
    monkeypatch.setenv("VISION_MODEL", "")
    get_settings.cache_clear()
    assert snapshot(result)["version"] == 1
    assert parse_file(uri.encode(), "s.txt").text == uri
    assert len(gateway) == 1


def test_csv_with_large_image_field(gateway):
    out = io.BytesIO()
    Image.effect_noise((400, 400), 60).save(out, "PNG")
    uri = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()
    assert len(uri) > 131072
    result = parse_file(f'before,"{uri}",after'.encode(), "report.csv")
    assert "План продаж" in result.text and "base64" not in result.text


def test_tiff_separate_frames_and_file_local_cache(gateway):
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), "blue").save(
        buf, "TIFF", save_all=True, append_images=[Image.new("RGB", (40, 30), "red")]
    )
    for _ in range(2):
        result = parse_file(buf.getvalue(), "chart.tiff")
        assert [s.location["frame"] for s in result.source_segments] == [1, 2]
        from pypdf import PdfReader

        pages = PdfReader(io.BytesIO(result.preview)).pages
        assert len(pages) == 2
        assert pages[1].images[0].image.getpixel((0, 0))[0] > 240
    assert len(gateway) == 4 and gateway[0] != gateway[1]


def test_malformed_data_uri_is_never_indexed(gateway):
    with pytest.raises(ValueError):
        parse_file(b"before data:image/png;base64,%%% after", "report.txt")
    assert not gateway


@pytest.mark.parametrize("ext", ["doc", "xls"])
def test_legacy_office_embedded_image(gateway, png, ext, tmp_path):
    from docx import Document
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as SheetImage
    from tests.unit.test_document_parsers_additional_formats import _libreoffice_convert

    source = tmp_path / f"source.{ext}x"
    if ext == "doc":
        doc = Document()
        doc.add_picture(io.BytesIO(png))
        doc.save(source)
    else:
        book = Workbook()
        book.active.add_image(SheetImage(io.BytesIO(png)), "B2")
        book.save(source)
    legacy = _libreoffice_convert(source, ext, tmp_path / "legacy")
    result = parse_file(legacy.read_bytes(), legacy.name)
    assert result.preview and result.preview.startswith(b"PK")
    assert "План продаж" in result.text
    assert result.properties["source_file_type"][0] == ext


@pytest.mark.parametrize(
    "url", ["", "http://test.invalid", "https://user@test.invalid", "https://test.invalid:bad"]
)
def test_insecure_or_invalid_endpoint_never_receives_content(gateway, monkeypatch, png, url):
    from relrag.infrastructure.document_parsers.vision import VisionUnavailable

    monkeypatch.setenv("VISION_API_BASE", url)
    get_settings.cache_clear()
    with pytest.raises(VisionUnavailable):
        parse_file(png, "image.png")
    assert not gateway


def test_image_pixel_budget_before_inference(gateway, monkeypatch, png):
    monkeypatch.setattr("relrag.infrastructure.document_parsers.vision._MAX_PIXELS", 10)
    with pytest.raises(ValueError, match="pixel"):
        parse_file(png, "image.png")
    assert not gateway


def test_email_plaintext_transcript(gateway, uri):
    from email.message import EmailMessage

    message = EmailMessage()
    message.set_content(f"00:12\n![Слайд][s]\n00:25\n[s]: {uri}")
    result = parse_file(message.as_bytes(), "transcript.eml")
    assert "base64" not in result.text
    assert (
        result.text.index("00:12") < result.text.index("План продаж") < result.text.index("00:25")
    )


def test_recognize_embedded_raster_in_slide_shape_fill(gateway, png):
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    pic = slide.shapes.add_picture(io.BytesIO(png), 0, 0)
    slide.shapes.add_textbox(0, Inches(1), Inches(4), Inches(1)).text = "after"
    # Use a picture as the background instead of a free-standing picture shape.
    fill = pic.element.blipFill
    background = slide.background.fill
    background.solid()
    solid = slide.element.xpath(".//p:bgPr/a:solidFill")[0]
    fill.tag = solid.tag.replace("solidFill", "blipFill")
    solid.getparent().replace(solid, fill)
    pic.element.getparent().remove(pic.element)
    out = io.BytesIO()
    prs.save(out)
    result = parse_file(out.getvalue(), "background.pptx")
    assert result.text.index("План продаж") < result.text.index("after")


async def test_reindex_gateway_outage_never_replaces_existing_index(gateway, monkeypatch, uri):
    import hashlib
    from unittest.mock import AsyncMock
    from uuid import uuid4

    from relrag.infrastructure.s3_ingestion.reindex import Original, refresh

    data = f"00:12\n![Screen]({uri})".encode()
    original = Original(
        uuid4(),
        "report.md",
        "v1",
        hashlib.sha256(data).digest(),
        "ready",
        uuid4(),
        b"h" * 32,
        "source",
        "text/markdown",
    )
    loader = AsyncMock()
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda *_: httpx.Response(503))
    assert await refresh(loader, "owner", uuid4(), "kb", original, data) == 503
    loader.execute.assert_not_awaited()


def test_sparse_sheet_with_image_only_visits_populated_cells(gateway, png, monkeypatch):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as SheetImage
    from openpyxl.worksheet.worksheet import Worksheet

    book = Workbook()
    sheet = book.active
    sheet["A1"], sheet["Z100"] = "before", "after"
    sheet.add_image(SheetImage(io.BytesIO(png)), "C2")
    out = io.BytesIO()
    book.save(out)

    # In non-streaming mode iter_rows creates every missing cell in the bounding box.
    monkeypatch.setattr(Worksheet, "iter_rows", lambda *_a, **_kw: pytest.fail("dense iteration"))
    result = parse_file(out.getvalue(), "sparse.xlsx")
    assert result.text.splitlines() == ["before", "[Изображение: План продаж 42]", "after"]


def test_zip_resolves_html_image_in_markdown(gateway, png):
    from zipfile import ZipFile

    out = io.BytesIO()
    with ZipFile(out, "w") as archive:
        archive.writestr("report.md", 'before <img alt="Слайд" src="assets/a%20b.png"> after')
        archive.writestr("assets/a b.png", png)
    result = parse_file(out.getvalue(), "report.zip")
    assert "before Слайд [Изображение: План продаж 42] after" in result.text


def test_pdf_inline_image(gateway):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    stream = DecodedStreamObject()
    stream.set_data(
        b"q 80 0 0 80 20 30 cm BI /W 4 /H 4 /CS /RGB /BPC 8 ID " + b"\x00\x00\xff" * 16 + b" EI Q\n"
    )
    page[NameObject("/Contents")] = writer._add_object(stream)
    out = io.BytesIO()
    writer.write(out)
    result = parse_file(out.getvalue(), "inline.pdf")
    assert "План продаж 42" in result.text


def test_truncated_image_still_returns_parse_error_with_vision_off(monkeypatch, gateway, png):
    monkeypatch.setenv("VISION_MODEL", "")
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="corrupted image"):
        parse_file(png[:60], "corrupted.png")
    assert not gateway
