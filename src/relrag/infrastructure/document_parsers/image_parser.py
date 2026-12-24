"""OCR standalone images using the same RapidOCR path as Open WebUI's PDF image extraction."""

import io
import threading
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from relrag.application.index_timing import measure
from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.base import ParseResult, join_source_parts
from relrag.infrastructure.document_parsers.metadata_keys import normalize_value_for_storage

_OCR_LOCK = threading.Lock()
_OCR_ENGINE: Any | None = None


def _get_ocr_engine() -> Any:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr import RapidOCR
        except ImportError as exc:
            raise ValueError(
                "Image OCR requires the RapidOCR package in the RelRAG worker"
            ) from exc
        with _OCR_LOCK:
            if _OCR_ENGINE is None:
                _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def parse_image(data: bytes, filename: str | None = None) -> ParseResult:
    """Run RapidOCR on an RGB image and return recognized text for indexing."""
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image file") from exc

    try:
        import numpy as np
    except ImportError as exc:
        raise ValueError("Image OCR requires NumPy in the RelRAG worker") from exc

    with measure("ocr"):
        engine = _get_ocr_engine()
        with _OCR_LOCK:
            result = engine(np.asarray(image))
    recognized = getattr(result, "txts", None) or []
    text = "\n".join(item.strip() for item in recognized if isinstance(item, str) and item.strip())
    if not text:
        raise ValueError("Image OCR found no searchable text")

    properties: dict[str, tuple[str, PropertyType]] = {}
    if filename:
        suffix = Path(filename).suffix.lstrip(".").lower()
        properties["source_file_name"] = (
            normalize_value_for_storage(Path(filename).name),
            PropertyType.STRING,
        )
        if suffix:
            properties["source_file_type"] = (suffix, PropertyType.STRING)
    boxes = getattr(result, "boxes", None)
    parts = []
    for i, word in enumerate(recognized):
        if not isinstance(word, str) or not word.strip():
            continue
        location: dict[str, object] = {"version": 1, "type": "image_region", "frame": 1}
        if boxes is not None and i < len(boxes):
            x, y = zip(*boxes[i], strict=True)
            location["rect"] = [float(min(x))/image.width, float(min(y))/image.height,
                                float(max(x))/image.width, float(max(y))/image.height]
        parts.append((word.strip(), location))
    text, segments = join_source_parts(parts, separator="\n")
    parsed = ParseResult(text, properties, segments)
    if (filename or "").lower().endswith((".tif", ".tiff")):
        preview = io.BytesIO()
        image.save(preview, format="PNG")
        parsed.preview = preview.getvalue()
    return parsed
