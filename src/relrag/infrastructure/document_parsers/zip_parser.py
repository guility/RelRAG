"""Index Markdown and referenced image assets in a ZIP without extracting files to disk."""

import io
import stat
import unicodedata
import zlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult, join_source_parts
from relrag.infrastructure.document_parsers.inline_images import markdown_images, relative_asset
from relrag.infrastructure.document_parsers.vision import ImageReader, VisionUnavailable

_MAX_ARCHIVE_BYTES = 8 * 1024**2
_MAX_MEMBER_BYTES = 2 * 1024**2
_MAX_TOTAL_BYTES = 16 * 1024**2
_MAX_ENTRIES = 256


def _member_path(entry: ZipInfo) -> str:
    name = entry.filename
    if name != entry.orig_filename or not name.isprintable() or "\\" in name or ":" in name:
        raise ValueError("Invalid ZIP member name")
    if len(name.encode()) > 512:
        raise ValueError("Expected a short UTF-8 ZIP path")
    path = unicodedata.normalize("NFC", name.removesuffix("/"))
    parts = path.split("/")
    if len(parts) > 8 or any(part in {"", ".", ".."} or len(part.encode()) > 255 for part in parts):
        raise ValueError("Invalid ZIP member path")
    return path


def _markdown_members(archive: ZipFile, assets: dict[str, ZipInfo] | None) -> list[ZipInfo]:
    """Check the whole directory before decompressing any member."""
    entries = archive.infolist()
    if len(entries) > _MAX_ENTRIES or sum(entry.file_size for entry in entries) > _MAX_TOTAL_BYTES:
        raise ValueError("ZIP exceeds the entry count or expanded size limit")
    seen: set[str] = set()
    members = []
    for entry in entries:
        path = _member_path(entry)
        if path in seen:
            raise ValueError("Duplicate ZIP path")
        seen.add(path)
        expected_type = stat.S_IFDIR if entry.is_dir() else stat.S_IFREG
        if stat.S_IFMT(entry.external_attr >> 16) not in {0, expected_type}:
            raise ValueError("Only regular files and directories are supported")
        if entry.flag_bits & 1 or entry.compress_type not in {ZIP_STORED, ZIP_DEFLATED}:
            raise ValueError("Encrypted or unsupported ZIP member")
        if entry.is_dir() and entry.file_size == 0:
            continue
        if assets is not None and path.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff")):
            if entry.file_size > _MAX_MEMBER_BYTES:
                raise ValueError("ZIP image exceeds the size limit")
            assets[path] = entry
            continue
        if entry.file_size > _MAX_MEMBER_BYTES or not entry.filename.lower().endswith(".md"):
            raise ValueError("ZIP accepts only Markdown files within the size limit")
        members.append(entry)
    return members


def parse_markdown_zip(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    if len(data) > _MAX_ARCHIVE_BYTES:
        raise ValueError("ZIP exceeds the archive size limit")
    parts: list[tuple[str, dict[str, object]]] = []
    try:
        # Some ZIP writers store UTF-8 names without setting the UTF-8 flag.
        with ZipFile(io.BytesIO(data), metadata_encoding="utf-8") as archive:
            assets: dict[str, ZipInfo] = {}
            for entry in _markdown_members(archive, assets if images else None):
                with archive.open(entry) as member:
                    raw = member.read(_MAX_MEMBER_BYTES + 1)
                if len(raw) != entry.file_size or b"\0" in raw:
                    raise ValueError("Invalid Markdown content in ZIP")
                text = raw.decode("utf-8-sig").strip()
                if images:
                    def lookup(ref: str, name: str = entry.filename) -> bytes | None:
                        asset = assets.get(relative_asset(name, ref) or "")
                        return archive.read(asset) if asset else None

                    text = markdown_images(text, images, lookup)
                if text:
                    # anchored_chunks splits inside a segment, never across archive members.
                    parts.append(
                        (
                            f"{entry.filename}\n{text}",
                            {
                                "version": 1,
                                "type": "text_block",
                                "block": len(parts) + 1,
                                "member": entry.filename,
                                "quote": text[:180],
                            },
                        )
                    )
    except VisionUnavailable:
        raise
    except (BadZipFile, EOFError, RuntimeError, UnicodeError, zlib.error) as exc:
        raise ValueError("Invalid ZIP or non-UTF-8 Markdown member") from exc
    if not parts:
        raise ValueError("ZIP contains no searchable Markdown")
    text, segments = join_source_parts(parts)
    properties = {}
    if filename:
        properties["source_file_name"] = (Path(filename).name, PropertyType.STRING)
        properties["source_file_type"] = ("zip", PropertyType.STRING)
    return ParseResult(text=text, properties=properties, source_segments=segments)
