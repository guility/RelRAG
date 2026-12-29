"""Extract searchable headers and text bodies from RFC 5322 email messages."""

from email import policy
from email.message import MIMEPart
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
from pathlib import Path

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult
from relrag.infrastructure.document_parsers.html_parser import extract_html
from relrag.infrastructure.document_parsers.inline_images import markdown_images
from relrag.infrastructure.document_parsers.metadata_keys import normalize_value_for_storage
from relrag.infrastructure.document_parsers.vision import ImageReader


def _decode_text(payload: bytes, charset: str | None) -> str:
    try:
        return payload.decode(charset or "utf-8", errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def _text_body(
    message: MIMEPart, images: ImageReader | None, inline: dict[str, bytes]
) -> tuple[str, bool]:
    """Return the selected body and whether it contains an embedded picture."""
    if message.is_attachment() or message.get_content_maintype() == "message":
        return "", False
    if message.is_multipart():
        parts = [p for p in message.iter_parts() if not p.is_attachment()]
        inline = inline.copy()
        for part in parts:
            if images and part.get_content_maintype() == "image" and (cid := part.get("Content-ID")):
                payload = part.get_payload(decode=True)
                if isinstance(payload, bytes):
                    inline["cid:" + str(cid).strip("<>")] = payload
        if message.get_content_subtype() == "alternative":
            # A text fallback must not hide pictures from a richer representation.
            fallback = ""
            for part in parts:
                body, illustrated = _text_body(part, images, inline)
                if illustrated:
                    return body, True
                if body and (not fallback or part.get_content_type() == "text/plain"):
                    fallback = body
            return fallback, False
        bodies = [_text_body(part, images, inline) for part in parts]
        return "\n\n".join(body for body, _ in bodies if body), any(flag for _, flag in bodies)

    kind = message.get_content_type()
    if kind not in {"text/plain", "text/html"}:
        return "", False
    raw = message.get_payload(decode=True)
    if not isinstance(raw, bytes) or not raw:
        return "", False
    text = _decode_text(raw, message.get_content_charset()).strip()
    if kind == "text/html":
        extractor = extract_html(text, images, inline.get)
        return extractor.text(), extractor.has_image
    rendered = markdown_images(text, images, inline.get) if images else text
    return rendered, rendered != text


def parse_eml(data: bytes, filename: str | None = None, *, images: ImageReader | None = None) -> ParseResult:
    """Extract email headers and readable message body; attachments remain out of the index."""
    try:
        message = BytesParser(policy=policy.default).parsebytes(data)
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted EML message: {exc}") from exc

    fields = ("Subject", "From", "To", "Cc", "Date")
    header_lines = [f"{field}: {message.get(field)}" for field in fields if message.get(field)]
    body, _ = _text_body(message, images, {})
    text = "\n".join([*header_lines, body]).strip()
    if not text:
        raise ValueError("EML message contains no searchable headers or text body")

    properties: dict[str, tuple[str, PropertyType]] = {}
    subject = message.get("Subject")
    sender = message.get("From")
    if subject:
        properties["title"] = (normalize_value_for_storage(str(subject)), PropertyType.STRING)
    if sender:
        properties["author"] = (normalize_value_for_storage(str(sender)), PropertyType.STRING)
    date_value = message.get("Date")
    if date_value:
        try:
            properties["created_date"] = (
                parsedate_to_datetime(str(date_value)).isoformat(),
                PropertyType.DATE,
            )
        except (TypeError, ValueError, OverflowError):
            pass
    if filename:
        properties["source_file_name"] = (
            normalize_value_for_storage(Path(filename).name),
            PropertyType.STRING,
        )
        properties["source_file_type"] = ("eml", PropertyType.STRING)
    return ParseResult(text=text, properties=properties)
