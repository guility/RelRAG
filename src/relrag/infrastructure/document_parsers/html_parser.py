"""Extract searchable text from HTML documents."""

from html.parser import HTMLParser
from pathlib import Path

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult
from relrag.infrastructure.document_parsers.metadata_keys import (
    normalize_value_for_storage,
)
from relrag.infrastructure.document_parsers.text_parser import parse_text

_BLOCK_TAGS = {
    "address",
    "article",
    "aside",
    "blockquote",
    "br",
    "dd",
    "div",
    "dl",
    "dt",
    "figcaption",
    "figure",
    "footer",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "li",
    "main",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "tr",
    "ul",
}
_IGNORED_TAGS = {"script", "style", "template"}


class _VisibleTextExtractor(HTMLParser):
    """Collect text nodes and useful image labels, excluding non-content markup."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._ignored_tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _IGNORED_TAGS:
            self._ignored_tags.append(tag)
            return
        if self._ignored_tags:
            return
        if tag in _BLOCK_TAGS:
            self._parts.append("\n")
        if tag in {"img", "area"}:
            attributes = dict(attrs)
            label = attributes.get("alt") or attributes.get("aria-label")
            if label:
                self._parts.extend((" ", label, " "))

    def handle_endtag(self, tag: str) -> None:
        if tag in _IGNORED_TAGS:
            for index in range(len(self._ignored_tags) - 1, -1, -1):
                if self._ignored_tags[index] == tag:
                    del self._ignored_tags[index:]
                    break
            return
        if not self._ignored_tags and tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._ignored_tags:
            self._parts.append(data)

    def text(self) -> str:
        lines = (" ".join(line.split()) for line in "".join(self._parts).splitlines())
        return "\n".join(line for line in lines if line)


def parse_html(data: bytes, filename: str | None = None) -> ParseResult:
    """Extract human-readable HTML text while retaining source-file metadata."""
    decoded = parse_text(data, filename)
    extractor = _VisibleTextExtractor()
    extractor.feed(decoded.text)
    extractor.close()
    text = extractor.text()
    if not text:
        raise ValueError("HTML document contains no searchable text")

    properties = decoded.properties
    if filename:
        suffix = Path(filename).suffix.lstrip(".").lower()
        properties["source_file_name"] = (
            normalize_value_for_storage(Path(filename).name),
            PropertyType.STRING,
        )
        if suffix:
            properties["source_file_type"] = (
                normalize_value_for_storage(suffix),
                PropertyType.STRING,
            )
    return ParseResult(text=text, properties=properties)
