"""Opt in with RELRAG_TEST_VISION=1. Uses only the generated test slide, no external files."""

import asyncio
import base64
import io
import os

import pytest
from PIL import Image, ImageDraw, ImageFont

from relrag.config import get_settings
from relrag.infrastructure.document_parsers import parse_file
from relrag.infrastructure.embedding.provider_factory import create_embedding_provider

pytestmark = pytest.mark.e2e


@pytest.mark.skipif(os.getenv("RELRAG_TEST_VISION") != "1", reason="requires a test LiteLLM key")
async def test_repeated_slide_to_giga_embeddings():
    settings = get_settings()
    assert settings.vision_model and settings.vision_api_base
    slide = Image.new("RGB", (720, 320), "white")
    draw = ImageDraw.Draw(slide)
    font = ImageFont.load_default(size=42)
    draw.text((40, 20), "TEST TRACK 781", fill="black", font=font)
    for x, value, color in [(100, 35, "blue"), (310, 72, "orange"), (520, 48, "green")]:
        draw.rectangle((x, 300 - 2 * value, x + 110, 300), fill=color)
        draw.text((x + 25, 245 - 2 * value), str(value), fill="black", font=font)
    png = io.BytesIO()
    slide.save(png, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
    data = f"00:12\n![Экран][s]\n00:25\n![Повтор][s]\n\n[s]: {uri}\n".encode()
    parsed = await asyncio.to_thread(parse_file, data, "transcript.md")
    assert "base64" not in parsed.text
    blocks = [parsed.text[s.start : s.end] for s in parsed.source_segments]
    assert blocks[::2] == ["00:12", "00:25"]
    for index in [1, 3]:
        assert blocks[index].startswith(blocks[index - 1] + " ")
        assert all(str(number) in blocks[index] for number in (781, 35, 72, 48))

    # Both requests must go to the same test gateway with the same scoped key.
    config = settings.model_copy(
        update={
            "embedding_provider": "openai",
            "embedding_api_url": settings.vision_api_base,
            "embedding_api_key": settings.vision_api_key.get_secret_value(),
            "embedding_model": "giga-embeddings",
            "embedding_dimensions": 1024,
        }
    )
    vectors = await create_embedding_provider(config).embed(blocks)
    assert len(vectors) == 4 and all(len(vector) == 1024 for vector in vectors)
