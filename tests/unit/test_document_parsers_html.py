"""Regression coverage for indexing native HTML knowledge files."""

import pytest

from relrag.infrastructure.document_parsers.html_parser import parse_html
from relrag.infrastructure.document_parsers.registry import parse_file, supported_extensions

HTML_SLIDE = """<!doctype html>
<html lang="ru">
  <head><title>ИИ — ответный слайд</title><style>.hidden { color: red }</style></head>
  <body>
    <h1>Тезисы Deck верны как факты, но это не проблемы</h1>
    <p>Первый год — фундамент &amp; базовые сервисы.</p>
    <ul><li>Нагрузка &times;8–&times;12 от плана.</li></ul>
    <img alt="Слайд о запросе к УК">
    <script>this should not be searchable</script>
  </body>
</html>""".encode()


def test_html_slide_extracts_visible_text_and_file_properties() -> None:
    result = parse_html(HTML_SLIDE, "Слайд ИИ - ответный.html")

    assert "Тезисы Deck верны как факты" in result.text
    assert "Первый год — фундамент & базовые сервисы." in result.text
    assert "Нагрузка ×8–×12 от плана." in result.text
    assert "Слайд о запросе к УК" in result.text
    assert "this should not be searchable" not in result.text
    assert ".hidden" not in result.text
    assert result.properties["source_file_name"][0] == "Слайд ИИ - ответный.html"
    assert result.properties["source_file_type"][0] == "html"


@pytest.mark.parametrize("filename", ["slide.html", "slide.htm", "slide.HTML"])
def test_registry_selects_html_by_filename(filename: str) -> None:
    result = parse_file(HTML_SLIDE, filename=filename)

    assert "Тезисы Deck верны как факты" in result.text


def test_registry_selects_html_by_mime_type() -> None:
    result = parse_file(HTML_SLIDE, content_type="text/html; charset=utf-8")

    assert "Тезисы Deck верны как факты" in result.text


def test_supported_extensions_contains_html_variants() -> None:
    assert {"html", "htm"}.issubset(supported_extensions())


def test_html_without_searchable_text_is_rejected() -> None:
    with pytest.raises(ValueError, match="no searchable text"):
        parse_html(b"<html><style>.x { display: none }</style></html>", "empty.html")
