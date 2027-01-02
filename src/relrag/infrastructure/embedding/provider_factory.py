"""Construct the configured embedding provider."""

from relrag.application.ports.embedding_provider import EmbeddingProvider
from relrag.config import Settings
from relrag.infrastructure.embedding.hashing_provider import HashingEmbeddingProvider
from relrag.infrastructure.embedding.openai_provider import OpenAIEmbeddingProvider


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Build an embedding provider from application settings."""
    if settings.embedding_provider == "hashing":
        return HashingEmbeddingProvider(dimensions=settings.embedding_dimensions)
    return OpenAIEmbeddingProvider(
        base_url=settings.embedding_api_url,
        api_key=settings.embedding_api_key,
        model=settings.embedding_model,
        timeout_seconds=settings.embedding_api_timeout_seconds,
        max_retries=settings.embedding_api_max_retries,
        batch_size=settings.embedding_batch_size,
        concurrency=settings.embedding_concurrency,
        litellm_bypass_cache=settings.embedding_litellm_bypass_cache,
    )
