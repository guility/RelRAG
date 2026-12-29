"""Extract searchable text from HTML documents."""

from html.parser import HTMLParser
from pathlib import Path

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult
from relrag.infrastructure.document_parsers.inline_images import (
    Lookup,
    image_bytes,
    with_transcript_times,
)
from relrag.infrastructure.document_parsers.metadata_keys import (
    normalize_value_for_storage,
)
from relrag.infrastructure.document_parsers.text_parser import parse_text
from relrag.infrastructure.document_parsers.vision import ImageReader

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

    def __init__(self, images: ImageReader | None = None, lookup: Lookup | None = None) -> None:
        self.images = images
        self.lookup = lookup
        self.has_image = False
        self._image_count = 0
        self._image_parts: dict[int, int] = {}
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._headings: dict[int, int] = {}
        self._ignored_tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _IGNORED_TAGS:
            self._ignored_tags.append(tag)
            return
        if self._ignored_tags:
            return
        if tag in _BLOCK_TAGS:
            self._parts.append("\n")
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._headings[len(self._parts)] = int(tag[1])
        if tag in {"img", "area", "image", "svg:image"}:
            attributes = dict(attrs)
            ref = attributes.get("src") or attributes.get("xlink:href") or attributes.get("href")
            data = None
            if self.images and tag != "area":
                self._image_count += 1
                if ref:
                    data = image_bytes(ref.strip(), self.lookup)
                if data is not None and self._image_parts:
                    # Adjacent inline images need distinct jump targets even in a single paragraph.
                    last = next(reversed(self._image_parts))
                    if not any("\n" in part for part in self._parts[last + 1:]):
                        self._parts.append("\n")
            label = attributes.get("alt") or attributes.get("aria-label")
            if label:
                self._parts.extend((" ", label, " "))
            if self.images and data is not None:
                self._image_parts[len(self._parts) + 1] = self._image_count
                self._parts.extend((" ", self.images.describe(data), " "))
                self.has_image = True

    def handle_endtag(self, tag: str) -> None:
        if tag in _IGNORED_TAGS:
            for index in range(len(self._ignored_tags) - 1, -1, -1):
                if self._ignored_tags[index] == tag:
                    del self._ignored_tags[index:]
                    break
            return
        if not self._ignored_tags and tag in _BLOCK_TAGS:
            self._parts.append("\n")
            if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self._headings[len(self._parts)] = 0

    def handle_data(self, data: str) -> None:
        if not self._ignored_tags:
            self._parts.append(data)

    def text(self) -> str:
        lines = (" ".join(line.split()) for line in "".join(self._parts).splitlines())
        text = "\n".join(line for line in lines if line)
        return with_transcript_times(text) if self.has_image else text

    def image_locations(self) -> dict[int, dict[str, object]]:
        """Match the normalized text block to its original HTML image ordinal."""
        locations: dict[int, dict[str, object]] = {}
        block = 0
        visible = False
        for i, part in enumerate(self._parts):
            if i in self._image_parts:
                locations.setdefault(block + 1, {"image_index": self._image_parts[i]})
            for piece in part.splitlines(keepends=True):
                visible = visible or bool(piece.strip())
                if piece.endswith(("\r", "\n")):
                    block += int(visible)
                    visible = False
        return locations

    def headings(self) -> dict[int, int]:
        """Track normalized visible blocks, including repeated heading labels."""
        labels = {}
        start = ordinal = level = 0
        for end, next_level in [*self._headings.items(), (len(self._parts), 0)]:
            lines = "".join(self._parts[start:end]).splitlines()
            count = sum(bool(line.strip()) for line in lines)
            if level and count:
                labels[ordinal] = level
            start, ordinal, level = end, ordinal + count, next_level
        return labels


def extract_html(
    text: str, images: ImageReader | None, lookup: Lookup | None = None
) -> _VisibleTextExtractor:
    extractor = _VisibleTextExtractor(images, lookup)
    extractor.feed(text)
    extractor.close()
    return extractor


def parse_html(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    """Extract human-readable HTML text while retaining source-file metadata."""
    decoded = parse_text(data, filename)
    extractor = extract_html(decoded.text, images)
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
    result = ParseResult(text=text, properties=properties)
    result.heading_levels = extractor.headings()
    if extractor.has_image:
        result.block_locations = extractor.image_locations()
    return result
