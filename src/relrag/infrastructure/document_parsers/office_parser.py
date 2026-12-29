"""Convert legacy Office documents to OOXML in a temporary directory before parsing."""

import shutil
import subprocess
import tempfile
from pathlib import Path

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult
from relrag.infrastructure.document_parsers.docx_parser import parse_docx
from relrag.infrastructure.document_parsers.metadata_keys import normalize_value_for_storage
from relrag.infrastructure.document_parsers.vision import ImageReader
from relrag.infrastructure.document_parsers.xlsx_parser import parse_xlsx


def _convert_with_libreoffice(data: bytes, source_ext: str, target_ext: str) -> bytes:
    """Convert Office bytes in an isolated temporary profile, leaving the source untouched."""
    converter = shutil.which("soffice") or shutil.which("libreoffice")
    if not converter:
        raise ValueError(
            "Legacy Office conversion requires LibreOffice (soffice) in the RelRAG worker"
        )

    with tempfile.TemporaryDirectory(prefix="relrag-office-") as temp_dir:
        root = Path(temp_dir)
        input_path = root / f"source.{source_ext}"
        output_dir = root / "converted"
        profile_dir = root / "profile"
        output_dir.mkdir()
        input_path.write_bytes(data)

        try:
            completed = subprocess.run(
                [
                    converter,
                    "--headless",
                    "--nologo",
                    "--nodefault",
                    "--nofirststartwizard",
                    f"-env:UserInstallation={profile_dir.as_uri()}",
                    "--convert-to",
                    target_ext,
                    "--outdir",
                    str(output_dir),
                    str(input_path),
                ],
                capture_output=True,
                check=False,
                timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"LibreOffice timed out converting .{source_ext}") from exc
        output_path = output_dir / f"source.{target_ext}"
        if completed.returncode != 0 or not output_path.is_file():
            raise ValueError(f"LibreOffice could not convert .{source_ext} to .{target_ext}")
        return output_path.read_bytes()


def _set_source_properties(
    result: ParseResult,
    filename: str | None,
    source_ext: str,
) -> ParseResult:
    """Keep metadata tied to the uploaded source rather than its temporary proxy."""
    if filename:
        result.properties["source_file_name"] = (
            normalize_value_for_storage(Path(filename).name),
            PropertyType.STRING,
        )
    result.properties["source_file_type"] = (source_ext, PropertyType.STRING)
    return result


def parse_doc(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    """Convert a legacy .doc file to temporary .docx and extract its text."""
    converted = _convert_with_libreoffice(data, "doc", "docx")
    result = _set_source_properties(parse_docx(converted, images=images), filename, "doc")
    result.preview = converted
    return result


def parse_xls(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    """Convert a legacy .xls file to temporary .xlsx and extract its cells."""
    converted = _convert_with_libreoffice(data, "xls", "xlsx")
    result = _set_source_properties(parse_xlsx(converted, images=images), filename, "xls")
    result.preview = converted
    return result
