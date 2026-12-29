"""A range in indexed text and its position in the original source."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SourceSegment:
    """Map a half-open text range to a stable source-document location."""

    start: int
    end: int
    location: dict[str, object]
    heading: int | None = None

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError("source segment must have a non-empty, non-negative range")
        if not self.location:
            raise ValueError("source segment location must not be empty")
