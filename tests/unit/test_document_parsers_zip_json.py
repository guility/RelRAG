"""Knowledge archives and JSON originals should both yield searchable passages."""

import io
import json
import stat
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import pytest

from relrag.application.use_cases.document.source_locations import anchored_chunks
from relrag.infrastructure.document_parsers import parse_file, supported_extensions


def _zip(entries: dict[str | ZipInfo, bytes], compression: int = ZIP_STORED) -> bytes:
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


@pytest.mark.parametrize("compression", [ZIP_STORED, ZIP_DEFLATED])
def test_archive_anchors_each_markdown_member_with_original_name(compression: int) -> None:
    entries: dict[str | ZipInfo, bytes] = {f"group{i}/": b"" for i in range(3)}
    for i in range(50):
        entries[f"group{i % 3}/Заметка {i}.MD"] = (f"# Заголовок {i}\n" + "a" * 14_250).encode(
            "utf-8-sig"
        )
    original = _zip(entries, compression)
    parsed = parse_file(original, "notes.ZIP", "application/octet-stream")
    assert "zip" in supported_extensions()
    assert parsed.properties["source_file_name"][0] == "notes.ZIP"
    assert parsed.properties["source_file_type"][0] == "zip"
    assert "\ufeff" not in parsed.text
    chunks, locations = anchored_chunks(parsed.text, parsed.source_segments, lambda t: [t])
    assert len(chunks) == 50
    for i, (chunk, location) in enumerate(zip(chunks, locations, strict=True)):
        member = f"group{i % 3}/Заметка {i}.MD"
        assert member in chunk and f"# Заголовок {i}\n" in chunk
        assert location and location["type"] == "text_block"
        assert location["member"] == member and location["block"] == i + 1
    assert parse_file(original, content_type="application/zip").text == parsed.text


@pytest.mark.parametrize(
    "name",
    [
        "../bad.md",
        "docs/../bad.md",
        "/bad.md",
        "D:/bad.md",
        "a\\bad.md",
        "a//bad.md",
        "a/./bad.md",
        "\u202ebad.md",
        "a/" * 10 + "bad.md",
        "a" * 256 + ".md",
        "nested.zip",
        "image.png",
    ],
)
def test_zip_rejects_unsafe_or_unsupported_members_without_partial_results(name: str) -> None:
    with pytest.raises(ValueError):
        parse_file(_zip({"valid.md": b"hello", name: b"invalid"}), "notes.zip")


def test_zip_rejects_links_and_ambiguous_names() -> None:
    link = ZipInfo("link.md")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with pytest.raises(ValueError):
        parse_file(_zip({link: b"real.md"}), "notes.zip")
    with pytest.raises(ValueError):
        parse_file(_zip({"é.md": b"one", "e\u0301.md": b"two"}), "notes.zip")
    with pytest.raises(ValueError):
        parse_file(_zip({"a.md.hidden.md": b"text"}).replace(b".hidden", b"\0hidden"), "a.zip")


@pytest.mark.parametrize("body", [b"\xff\xfe", b"\0binary", b"", b" \r\n"])
def test_zip_rejects_non_utf8_binary_or_empty_content(body: bytes) -> None:
    with pytest.raises(ValueError):
        parse_file(_zip({"note.md": body}), "notes.zip")


def test_zip_rejects_corruption_encryption_and_oversized_inputs() -> None:
    data = _zip({"note.md": b"good"})
    encrypted = bytearray(data)
    encrypted[encrypted.index(b"PK\x01\x02") + 8] |= 1
    for original in (data[:-30], data.replace(b"good", b"oops"), bytes(encrypted)):
        with pytest.raises(ValueError):
            parse_file(original, "notes.zip")
    with pytest.raises(ValueError):
        parse_file(_zip({f"{i}.md": b"a" for i in range(257)}), "notes.zip")
    with pytest.raises(ValueError):
        parse_file(_zip({"big.md": b"a" * (2 * 1024**2 + 1)}, ZIP_DEFLATED), "notes.zip")
    with pytest.raises(ValueError):
        parse_file(_zip({f"{i}.md": b"a" * 1024**2 for i in range(17)}, ZIP_DEFLATED), "a.zip")
    with pytest.raises(ValueError):
        parse_file(b"\0" * (8 * 1024**2) + data, "notes.zip")


def test_json_decodes_escaped_terms_without_losing_the_document_name() -> None:
    value = {"title": "Сведения", "items": [{"number": 42}, {"flag": False}]}
    data = json.dumps(value).encode("utf-8-sig")
    parsed = parse_file(data, "note.JSON", "text/plain")
    assert "json" in supported_extensions()
    assert parsed.properties["source_file_name"][0] == "note.JSON"
    assert parsed.properties["source_file_type"][0] == "json"
    assert "Сведения" in parsed.text and json.loads(parsed.text) == value
    assert parsed.source_segments[0].location["type"] == "text_block"
    assert parse_file(data, content_type="application/json; charset=utf-8").text == parsed.text


@pytest.mark.parametrize(
    "data",
    [b"\xff", b"NaN", b"{invalid", b"[" * 65 + b"]" * 65],
    ids=["encoding", "non-finite", "syntax", "depth"],
)
def test_json_rejects_invalid_input(data: bytes) -> None:
    with pytest.raises(ValueError):
        parse_file(data, "notes.json")
