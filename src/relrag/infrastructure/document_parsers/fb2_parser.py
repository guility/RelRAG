"""Extract readable text and metadata from FictionBook 2 XML."""

import xml.etree.ElementTree as ET
from pathlib import Path

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult
from relrag.infrastructure.document_parsers.metadata_keys import normalize_value_for_storage

_TEXT_BLOCKS = {"title", "subtitle", "p", "text-author", "date", "v", "cite"}


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _first_text(parent: ET.Element, name: str) -> str | None:
    for element in parent.iter():
        if _local_name(element.tag) == name:
            value = " ".join("".join(element.itertext()).split())
            if value:
                return value
    return None


def _author_name(title_info: ET.Element) -> str | None:
    for author in title_info.iter():
        if _local_name(author.tag) != "author":
            continue
        fields = []
        for field in ("first-name", "middle-name", "last-name", "nickname"):
            value = _first_text(author, field)
            if value:
                fields.append(value)
        if fields:
            return " ".join(fields)
    return None


def _body_text(body: ET.Element) -> list[str]:
    result: list[str] = []

    def visit(element: ET.Element) -> None:
        if _local_name(element.tag) in _TEXT_BLOCKS:
            value = " ".join("".join(element.itertext()).split())
            if value:
                result.append(value)
            return
        for child in element:
            if _local_name(child.tag) != "binary":
                visit(child)

    visit(body)
    return result


def parse_fb2(data: bytes, filename: str | None = None) -> ParseResult:
    """Read FictionBook XML without indexing embedded base64 images."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid or corrupted FB2 document: {exc}") from exc
    if _local_name(root.tag).lower() != "fictionbook":
        raise ValueError("XML document is not a FictionBook (FB2) document")

    title_info = next(
        (element for element in root.iter() if _local_name(element.tag) == "title-info"),
        None,
    )
    body_elements = [element for element in root if _local_name(element.tag) == "body"]
    parts = [text for body in body_elements for text in _body_text(body)]
    if not parts:
        raise ValueError("FB2 document contains no searchable book text")

    properties: dict[str, tuple[str, PropertyType]] = {}
    if title_info is not None:
        title = _first_text(title_info, "book-title")
        author = _author_name(title_info)
        language = _first_text(title_info, "lang")
        if title:
            properties["title"] = (normalize_value_for_storage(title), PropertyType.STRING)
        if author:
            properties["author"] = (normalize_value_for_storage(author), PropertyType.STRING)
        if language:
            properties["language"] = (normalize_value_for_storage(language), PropertyType.STRING)
    if filename:
        properties["source_file_name"] = (
            normalize_value_for_storage(Path(filename).name),
            PropertyType.STRING,
        )
        properties["source_file_type"] = ("fb2", PropertyType.STRING)
    return ParseResult(text="\n\n".join(parts), properties=properties)
