"""Map indexed chunks back to parser-provided source coordinates."""

from collections.abc import Callable, Iterable, Iterator
from uuid import UUID

from relrag.domain.value_objects import SourceSegment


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
