"""Resolve inline images and document-local assets without fetching URLs or opening files."""

import posixpath
import re
from collections.abc import Callable
from urllib.parse import unquote, urlsplit

from relrag.infrastructure.document_parsers.vision import ImageReader, decode_image

Lookup = Callable[[str], bytes | None]
_DATA = re.compile(r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/=]+", re.I)
_DEFINITION = re.compile(
    r'(?m)^ {0,3}\[([^\]\r\n]+)\]:[ \t]*<?([^\s>]+)>?(?:[ \t]+["\x27(][^\r\n]*)?[ \t]*\r?$'
)
_IMAGE = re.compile(
    r"!\[([^\]\r\n]*)\](?:\[([^\]\r\n]*)\]|\([ \t]*(?:<([^>\r\n]+)>|([^\s)]+))"
    r'(?:[ \t]+["\x27][^"\x27\r\n]*["\x27])?[ \t]*\))?'
)


def relative_asset(document: str, ref: str) -> str | None:
    """Return a path inside a ZIP or EPUB, never a host path."""
    url = urlsplit(ref)
    path = unquote(url.path)
    if url.scheme or url.netloc or path.startswith("/") or "\\" in path:
        return None
    name = posixpath.normpath(posixpath.join(posixpath.dirname(document), path))
    return None if name.startswith("../") or name == ".." else name


def image_bytes(ref: str, lookup: Lookup | None = None) -> bytes | None:
    if _DATA.fullmatch(ref):
        return decode_image(ref.partition(",")[2])
    if ref.lower().startswith("data:image/"):
        raise ValueError("Invalid inline image data")
    return lookup(ref) if lookup else None


def replace_data(text: str, images: ImageReader) -> str:
    result = _DATA.sub(lambda m: images.describe(decode_image(m[0].partition(",")[2])), text)
    if re.search(r"data:image/[^\s,]+;base64,", result, re.I):
        raise ValueError("Invalid inline image data")
    return result


_CLOCK = r"(?:\d{1,2}:)?[0-5]\d:[0-5]\d"
_TIMECODE = re.compile(rf"[ \t]*(\[{_CLOCK}\]|{_CLOCK})(?=\s|$)")


def image_timecode(line: str) -> str | None:
    match = _TIMECODE.match(line)
    return match[1] if match and "[Изображение: " in line else None


def with_transcript_times(text: str, original: str | None = None) -> str:
    """Copy only the time adjacent to a standalone image, never across a blank line."""
    lines = text.splitlines(keepends=True)
    raw = original.splitlines() if original is not None else None
    for i, line in enumerate(lines):
        if not i or "[Изображение: " not in line or _TIMECODE.match(line):
            continue
        if raw is not None and (
            i >= len(raw) or not raw[i].lstrip().lower().startswith(("![", "<img", "data:image/"))
        ):
            continue
        previous = lines[i - 1]
        if "[Изображение: " not in previous and (match := _TIMECODE.match(previous)):
            lines[i] = match[1] + " " + line.lstrip()
    return "".join(lines)


def markdown_images(text: str, images: ImageReader, lookup: Lookup | None = None) -> str:
    if "data:image/" not in text.lower() and lookup is None:
        return text
    definitions = {m[1].strip().casefold(): m[2] for m in _DEFINITION.finditer(text)}
    used: set[str] = set()

    def replace(m: re.Match[str]) -> str:
        label = (m[2] or m[1]).strip().casefold()
        direct = m[3] or m[4]
        ref = direct or definitions.get(label)
        if not ref:
            return m[0]
        data = image_bytes(ref, lookup)
        if data is None:
            return m[0]
        if not direct:
            used.add(label)
        return (m[1] + " " if m[1] else "") + images.describe(data)

    def html_image(match: re.Match[str]) -> str:
        # Reuse the HTML parser for inline tags without treating Markdown as an HTML page.
        from relrag.infrastructure.document_parsers.html_parser import extract_html

        extractor = extract_html(match[0], images, lookup)
        return extractor.text() if extractor.has_image else match[0]

    result = re.sub(r"<img\b[^<>]*>", html_image, text, flags=re.I)
    result = _IMAGE.sub(replace, result)
    result = _DEFINITION.sub(
        lambda m: "" if m[1].strip().casefold() in used or _DATA.fullmatch(m[2]) else m[0], result
    )
    return with_transcript_times(replace_data(result, images), text)
