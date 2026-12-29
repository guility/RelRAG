"""Map indexed chunks back to parser-provided source coordinates."""

from collections.abc import Callable, Iterable, Iterator
from uuid import UUID

from relrag.domain.value_objects import SourceSegment


def map_chunk_locations(
    content: str,
    chunks: list[str],
    source_segments: list[SourceSegment] | None,
    chunk_overlap: int = 0,
) -> list[dict[str, object] | None]:
    """Return the source location containing each chunk's first indexed character."""
    if not source_segments:
        return [None] * len(chunks)

    locations: list[dict[str, object] | None] = []
    search_from = 0
    for chunk in chunks:
        start = content.find(chunk, search_from)
        if start < 0:
            start = content.find(chunk)
        if start < 0:
            locations.append(None)
            continue

        end = start + len(chunk)
        overlapping = [
            segment
            for segment in source_segments
            if segment.start < end and segment.end > start
        ]
        if overlapping:
            # A chunk may cross a page or slide boundary. Focus the source
            # segment containing its first indexed character when possible.
            segment = next(
                (item for item in overlapping if item.start <= start < item.end),
                overlapping[0],
            )
            locations.append(segment.location)
        else:
            locations.append(None)
        search_from = start + max(1, len(chunk) - max(0, chunk_overlap))

    return locations


def with_timecode(text: str, location: dict[str, object]) -> str:
    time = location.get("timecode")
    if time and not text.lstrip().startswith(str(time)):
        return f"{time} {text}"
    return text


def anchored_chunks(
    content: str,
    segments: list[SourceSegment] | None,
    split: Callable[[str], list[str]],
) -> tuple[list[str], list[dict[str, object] | None]]:
    """Split *inside* source units. Never guess a coordinate from a neighbouring unit."""
    if not segments:
        chunks = split(content)
        return chunks, [None] * len(chunks)
    chunks = []
    locations: list[dict[str, object] | None] = []
    for segment in segments:
        unit = content[segment.start:segment.end]
        loc = segment.location
        if not unit.strip():
            continue
        for part in split(unit):
            if not part.strip():
                continue
            if loc["type"] == "spreadsheet_range":
                # Give the model a way to distinguish the same identifier on several sheets.
                part = f"{loc['sheet']}!{loc['range']}\n{part}"
            chunks.append(with_timecode(part, loc))
            locations.append(loc)
    if not chunks:
        raise ValueError("No searchable source segments")
    return chunks, locations


def passages_in_window(
    content: str,
    chunks: Iterable[tuple[UUID | str, str, dict[str, object] | None]],
    start: int,
    end: int,
) -> Iterator[dict[str, object]]:
    """Resolve paginated file reads to the same passage IDs used by hybrid search."""
    last = 0
    for chunk_id, chunk, location in chunks:
        if not location:
            continue
        text = chunk
        if location.get("type") == "spreadsheet_range":
            text = chunk.removeprefix(f"{location['sheet']}!{location['range']}\n")
        # Continuation chunks repeat the time, but the source only contains it once.
        if time := location.get("timecode"):
            prefix = f"{time} "
            body = text.removeprefix(prefix)
            begin = content.find(body, last)
            if begin >= 0 and not content.startswith(prefix, max(last, begin - len(prefix))):
                text = body
        pos = content.find(text, last)
        if pos < 0:
            continue
        if pos >= end:
            return
        last = pos + 1  # Consecutive chunks within a long passage may overlap.
        if pos + len(text) > start:
            excerpt = content[max(start, pos):min(end, pos + len(text))]
            yield {"chunk_id": str(chunk_id), "location": location, "start": pos,
                   "end": pos + len(text), "content": with_timecode(excerpt, location)}
