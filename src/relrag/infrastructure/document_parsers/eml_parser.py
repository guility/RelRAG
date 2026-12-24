"""Extract searchable headers and text bodies from RFC 5322 email messages."""

from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
from pathlib import Path

from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult
from relrag.infrastructure.document_parsers.html_parser import parse_html
from relrag.infrastructure.document_parsers.metadata_keys import normalize_value_for_storage


def _text_body(message: EmailMessage) -> str:
    plain_parts: list[str] = []
    html_parts: list[bytes] = []
    for part in message.walk():
        if part.is_multipart() or part.get_content_disposition() == "attachment":
            continue
        if part.get_content_maintype() != "text":
            continue
        if part.get_content_subtype() == "plain":
            try:
                body = part.get_content()
            except (LookupError, UnicodeDecodeError):
                payload = part.get_payload(decode=True) or b""
                if not isinstance(payload, bytes):
                    continue
                body = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
            if isinstance(body, str) and body.strip():
                plain_parts.append(body.strip())
        elif part.get_content_subtype() == "html":
            payload = part.get_payload(decode=True)
            if isinstance(payload, bytes) and payload:
                html_parts.append(payload)

    if plain_parts:
        return "\n\n".join(plain_parts)
    for body in html_parts:
        try:
            return parse_html(body).text
        except ValueError:
            continue
    return ""


def parse_eml(data: bytes, filename: str | None = None) -> ParseResult:
    """Extract email headers and readable message body; attachments remain out of the index."""
    try:
        message = BytesParser(policy=policy.default).parsebytes(data)
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted EML message: {exc}") from exc

    fields = ("Subject", "From", "To", "Cc", "Date")
    header_lines = [f"{field}: {message.get(field)}" for field in fields if message.get(field)]
    body = _text_body(message)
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
