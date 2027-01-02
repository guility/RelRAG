"""Same chunk contract for a managed upload and an explicit repair."""

import pytest
import tiktoken

from relrag.application.use_cases.document.file_chunks import FileProfile, file_chunks
from relrag.infrastructure.document_parsers.registry import parse_file


def split(text, depth=2, limit=1000):
    parsed = parse_file(text.encode(), "test.md", "text/markdown")
    return file_chunks(
        parsed.text, parsed.source_segments, FileProfile("md", "headings", limit, depth)
    )


def test_headings_not_lines_preserve_quotes_and_first_source_block():
    text = "# Trial\r\nNCT001\r\n\r\n## Arms\r\n### A\r\n- a\r\n- b\r\n## Arms\r\nB"
    parts, locations = split(text)
    assert parts == ["# Trial\r\nNCT001", "## Arms\r\n### A\r\n- a\r\n- b", "## Arms\r\nB"]
    assert [loc["block"] for loc in locations] == [1, 3, 7]
    assert locations[-1]["occurrence"] == 2
    assert split(text, 1)[0] == [text]


def test_skip_fences_and_nonheadings():
    text = (
        "preface\n# Heading\n```python\n## fake\n```\n~~~\n# fake\n~~~\n##tag\n    # code\n## Real"
    )
    assert split(text)[0] == ["preface", text[8 : text.index("\n## Real")], "## Real"]


@pytest.mark.parametrize("limit", [64, 1000])
def test_strict_token_cap_and_lossless_unicode(limit):
    text = "# Trial\n" + "Новый препарат🙂中<|endoftext|> " * 450 + "\n## End\nDone"
    parts, locations = split(text, limit=limit)
    assert len(parts) > 3 and len(parts) == len(locations)
    enc = tiktoken.get_encoding("cl100k_base")
    assert all(0 < len(enc.encode_ordinary(p)) <= limit and "\ufffd" not in p for p in parts)
    assert "".join("".join(parts).split()) == "".join(text.split())
    assert all(p in text for p in parts)
    assert locations[-1]["block"] == 3


def test_exact_limit_and_long_section_prefer_complete_lines():
    enc = tiktoken.get_encoding("cl100k_base")
    first = "hello" + " hello" * 999
    assert len(enc.encode_ordinary(first)) == 1000
    assert split(first)[0] == [first]
    assert split(first + "\nnew line")[0] == [first, "new line"]
    assert split("a\nb\nc")[0] == ["a\nb\nc"]
