"""Regression coverage for indexing native HTML knowledge files."""

import pytest

from relrag.infrastructure.document_parsers.html_parser import parse_html
from relrag.infrastructure.document_parsers.registry import parse_file, supported_extensions

HTML_SLIDE = """<!doctype html>
<html lang="ru">
  <head><title>Астрономия — учебный слайд</title><style>.hidden { color: red }</style></head>
  <body>
    <h1>Наблюдения за Луной с телескопом Luna</h1>
    <p>Программа вечера — кратеры &amp; лунные моря.</p>
    <ul><li>Увеличение &times;20–&times;60.</li></ul>
    <img alt="Карта видимой стороны Луны">
    <script>this should not be searchable</script>
  </body>
</html>""".encode()


def test_html_slide_extracts_visible_text_and_file_properties() -> None:
    result = parse_html(HTML_SLIDE, "Слайд - наблюдения за Луной.html")

    assert "Наблюдения за Луной с телескопом Luna" in result.text
    assert "Программа вечера — кратеры & лунные моря." in result.text
    assert "Увеличение ×20–×60." in result.text
    assert "Карта видимой стороны Луны" in result.text
    assert "this should not be searchable" not in result.text
    assert ".hidden" not in result.text
    assert result.properties["source_file_name"][0] == "Слайд - наблюдения за Луной.html"
    assert result.properties["source_file_type"][0] == "html"


@pytest.mark.parametrize("filename", ["slide.html", "slide.htm", "slide.HTML"])
def test_registry_selects_html_by_filename(filename: str) -> None:
    result = parse_file(HTML_SLIDE, filename=filename)

    assert "Наблюдения за Луной с телескопом Luna" in result.text


def test_registry_selects_html_by_mime_type() -> None:
    result = parse_file(HTML_SLIDE, content_type="text/html; charset=utf-8")

    assert "Наблюдения за Луной с телескопом Luna" in result.text


def test_supported_extensions_contains_html_variants() -> None:
    assert {"html", "htm"}.issubset(supported_extensions())


def test_html_without_searchable_text_is_rejected() -> None:
    with pytest.raises(ValueError, match="no searchable text"):
        parse_html(b"<html><style>.x { display: none }</style></html>", "empty.html")
