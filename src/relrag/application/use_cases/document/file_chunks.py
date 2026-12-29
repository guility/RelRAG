"""Per-format indexing of the extracted text, without rewriting source documents."""

import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import groupby

import tiktoken
from openpyxl.utils.cell import get_column_letter, range_boundaries

from relrag.application.use_cases.document.markdown_chunks import bounded_parts, sections
from relrag.application.use_cases.document.source_locations import with_timecode
from relrag.domain.value_objects import SourceSegment

# The admin client presents this same allowlist. A missing rule always means
# the collection's existing character splitter (not a token limit).
MODES: dict[str, tuple[str, ...]] = {
    "md": ("headings", "paragraphs", "lines", "sentences", "tokens"),
    "txt": ("paragraphs", "lines", "sentences", "tokens"),
    "zip": ("members", "headings", "paragraphs"),
    "json": ("items", "tokens"),
    "pdf": ("pages", "paragraphs", "lines", "sentences"),
    "pptx": ("slides", "lines", "sentences"),
    "epub": ("chapters", "blocks", "sentences"),
    "fb2": ("paragraphs", "blocks", "sentences"),
    "eml": ("paragraphs", "lines", "sentences", "tokens"),
    **dict.fromkeys(("htm", "html", "doc", "docx"), ("headings", "blocks", "sentences", "tokens")),
    **dict.fromkeys(("csv", "tsv", "xls", "xlsx"), ("rows", "sheet")),
    **dict.fromkeys(
        ("png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff", "webp"), ("regions", "frame")
    ),
}
GROUPS = (
    "blocks",
    "rows",
    "pages",
    "slides",
    "regions",
    "lines",
    "sentences",
    "items",
    "paragraphs",
)


@dataclass(frozen=True)
class FileProfile:
    extension: str
    mode: str
    max_tokens: int
    heading_depth: int = 2
    group_size: int = 1

    def __post_init__(self) -> None:
        if self.mode not in MODES.get(self.extension, ()):
            raise ValueError("Unsupported file type or boundary")
        for value, low, high in (
            (self.max_tokens, 64, 1000),
            (self.heading_depth, 1, 6),
            (self.group_size, 1, 100),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError("Invalid chunk parameter")


def _items(text: str) -> Iterator[int]:
    # The parser already validated and rendered JSON. Split top-level fields
    # or array members without treating commas inside strings as separators.
    depth = 0
    quoted = escaped = False
    for pos, char in enumerate(text):
        if escaped:
            escaped = False
        elif char == "\\" and quoted:
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif not quoted:
            if char in "[{":
                depth += 1
            elif char in "]}":
                depth -= 1
            elif char == "," and depth == 1:
                yield pos + 1


def _groups(starts: list[int], end: int, size: int) -> Iterator[tuple[int, int]]:
    for i in range(0, len(starts), size):
        yield starts[i], starts[i + size] if i + size < len(starts) else end


def _subdivide(text: str, rule: FileProfile) -> Iterator[tuple[int, int]]:
    if rule.mode == "headings":
        yield from sections(text, rule.heading_depth)
        return
    if rule.mode == "items":
        starts = [0, *_items(text)]
    else:
        pattern = {
            "paragraphs": r"\r?\n[ \t]*\r?\n",
            "chapters": r"\n\n+",
            "sentences": r"(?<=[.!?。！？])\s+",
            "lines": r"\r?\n",
        }.get(rule.mode)
        starts = [0, *(m.end() for m in re.finditer(pattern, text))] if pattern else [0]
    yield from _groups(starts, len(text), rule.group_size)


def _ranges(
    text: str, segments: list[SourceSegment], rule: FileProfile
) -> Iterator[tuple[int, int]]:
    if rule.mode in ("rows", "sheet", "regions", "frame"):
        key = "sheet" if rule.mode in ("rows", "sheet") else "frame"
        for _, group in groupby(segments, key=lambda s: s.location[key]):
            batch = list(group)
            size = len(batch) if rule.mode == key else rule.group_size
            yield from _groups([s.start for s in batch], batch[-1].end, size)
    elif rule.mode in ("pages", "slides", "blocks", "members"):
        yield from _groups([s.start for s in segments], len(text), rule.group_size)
    elif rule.extension in ("zip", "pdf", "pptx"):
        # Never blend unrelated entries, pages or slides for finer modes.
        for segment in segments:
            for a, b in _subdivide(text[segment.start : segment.end], rule):
                yield segment.start + a, segment.start + b
    elif rule.mode == "headings" and rule.extension != "md":
        headings = [
            s.start for s in segments if s.heading and s.heading <= rule.heading_depth and s.start
        ]
        yield from _groups([0, *headings], len(text), 1)
    else:
        yield from _subdivide(text, rule)


def _timed_ranges(
    text: str, segments: list[SourceSegment], rule: FileProfile
) -> Iterator[tuple[int, int, str]]:
    """Keep each timed image separate even when the profile groups several lines."""
    timed = iter(s for s in segments if s.location.get("timecode"))
    image = next(timed, None)
    for start, stop in _ranges(text, segments, rule):
        while image and image.start < stop:
            if start < image.start:
                yield start, image.start, ""
            if image.end > start:
                yield max(start, image.start), min(stop, image.end), str(image.location["timecode"])
                start = min(stop, image.end)
            if image.end > stop:
                break
            image = next(timed, None)
        if start < stop:
            yield start, stop, ""


def file_chunks(
    text: str,
    segments: list[SourceSegment],
    rule: FileProfile,
) -> tuple[list[str], list[dict[str, object] | None]]:
    if not segments:
        raise ValueError("Missing source coordinates")
    encoding = tiktoken.get_encoding("cl100k_base")
    ends = [s.end for s in segments]
    chunks: list[str] = []
    locations: list[dict[str, object] | None] = []
    for start, stop, time in _timed_ranges(text, segments, rule):
        reserve = len(encoding.encode_ordinary(time + " ")) if time else 0
        for pos, chunk in bounded_parts(text, start, stop, encoding, rule.max_tokens - reserve):
            loc = segments[bisect_right(ends, pos)].location
            if loc["type"] == "spreadsheet_range":
                rows = segments[
                    bisect_right(ends, pos) : bisect_right(ends, pos + len(chunk) - 1) + 1
                ]
                bounds = [range_boundaries(str(s.location["range"])) for s in rows]
                left = get_column_letter(min(b[0] for b in bounds))
                right = get_column_letter(max(b[2] for b in bounds))
                area = f"{left}{bounds[0][1]}:{right}{bounds[-1][3]}"
                loc = {**loc, "range": area}
                prefix = f"{loc['sheet']}!{area}\n"
                if len(encoding.encode_ordinary(prefix + chunk)) <= rule.max_tokens:
                    chunk = prefix + chunk
            chunks.append(with_timecode(chunk, loc))
            locations.append(loc)
    if not chunks:
        raise ValueError("No searchable content")
    return chunks, locations
