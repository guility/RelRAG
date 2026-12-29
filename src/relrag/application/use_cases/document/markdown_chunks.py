"""Token-bounded Markdown sections, with the parser's original citation coordinates."""

import re
from collections.abc import Iterator

import tiktoken

_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]|$)")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def sections(text: str, depth: int) -> Iterator[tuple[int, int]]:
    start = 0
    closing = None
    for line in re.finditer(r"[^\r\n]+", text):
        value = line.group()
        if closing:
            if closing.fullmatch(value):
                closing = None
            continue
        if fence := _FENCE.match(value):
            marker = fence[1]
            if marker[0] != "`" or "`" not in fence[2]:
                closing = re.compile(r" {0,3}" + marker[0] + "{" + str(len(marker)) + r",}[ \t]*")
            continue
        heading = _HEADING.match(value)
        if heading and len(heading[1]) <= depth:
            yield start, line.start()
            start = line.start()
    yield start, len(text)


def _cut(sample: str, encoding: tiktoken.Encoding, limit: int) -> int:
    tokens = encoding.encode_ordinary(sample)
    if len(tokens) <= limit:
        return len(sample)
    # A BPE boundary may be inside a UTF-8 character. Only slice the original string.
    end = len(encoding.decode(tokens[:limit], errors="ignore"))
    floor = end * 3 // 4
    for boundary in ("\n\n", "\n", ". ", " "):
        if sample.startswith("\n", end) or sample.startswith("\r", end):
            break
        at = sample.rfind(boundary, floor, end)
        if at >= 0:
            end = at + len(boundary)
            break
    # Retokenizing a detached prefix can change the final token(s).
    while end and len(encoding.encode_ordinary(sample[:end].strip())) > limit:
        end -= 1
    if not end:
        raise ValueError("Token limit cannot contain a single character")
    return end


def bounded_parts(
    text: str, start: int, stop: int, encoding: tiktoken.Encoding, limit: int
) -> Iterator[tuple[int, str]]:
    while start < stop:
        while start < stop and text[start].isspace():
            start += 1
        if start >= stop:
            break
        sample = text[start : min(stop, start + limit * 12)]
        size = _cut(sample, encoding, limit)
        chunk = sample[:size].rstrip()
        while len(encoding.encode_ordinary(chunk)) > limit:
            size = _cut(chunk, encoding, limit)
            chunk = chunk[:size].rstrip()
        yield start, chunk
        start += size
