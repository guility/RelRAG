"""Models API - list available embedding models from embedding API."""

import ssl

import falcon.asgi
import httpx

from relrag.application.use_cases.embedding_validation import SUPPORTED_HNSW_DIMENSIONS
from relrag.config import Settings, get_settings

# Default dimensions for known models (fallback when API doesn't provide)
DEFAULT_MODEL_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "evraz-gte-qwen2-embed": 1024,
    "giga-embeddings": 2048,
    "ai-sage/Giga-Embeddings-instruct-480M-0826": 1024,
}


def _fetch_models_sync(settings: Settings) -> list[dict[str, str | int]]:
    """Fetch models from embedding API (sync, run in executor)."""
    models: list[dict[str, str | int]] = []
    url = f"{settings.embedding_api_url.rstrip('/')}/models"
    headers = {"Accept": "application/json"}
    if settings.embedding_api_key:
        headers["Authorization"] = f"Bearer {settings.embedding_api_key}"
    try:
        response = httpx.get(
            url, headers=headers, timeout=10, verify=ssl.create_default_context(),
            follow_redirects=False,
        )
        response.raise_for_status()
        for m in response.json().get("data", []):
            mid = m.get("id", "")
            if "embed" in mid.lower():
                dim = int(m.get("dimensions") or DEFAULT_MODEL_DIMENSIONS.get(mid, 1536))
                if dim not in SUPPORTED_HNSW_DIMENSIONS:
                    continue
                models.append({"id": mid, "dimensions": dim})
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        return []
    return models


class ModelsResource:
    """GET /v1/models - list embedding models from embedding API."""

    async def on_get(self, req: falcon.asgi.Request, resp: falcon.asgi.Response) -> None:
        """Return available embedding models with dimensions."""
        import asyncio

        settings = get_settings()
        loop = asyncio.get_event_loop()
        models = await loop.run_in_executor(None, _fetch_models_sync, settings)

        if not models:
            for mid, dim in DEFAULT_MODEL_DIMENSIONS.items():
                if dim in SUPPORTED_HNSW_DIMENSIONS:
                    models.append({"id": mid, "dimensions": dim})
            if settings.embedding_model and not any(
                m["id"] == settings.embedding_model for m in models
            ):
                dim = DEFAULT_MODEL_DIMENSIONS.get(settings.embedding_model, 1536)
                if dim in SUPPORTED_HNSW_DIMENSIONS:
                    models.insert(
                        0,
                        {"id": settings.embedding_model, "dimensions": dim},
                    )

        resp.media = {"items": models}
        resp.status = falcon.HTTP_200
