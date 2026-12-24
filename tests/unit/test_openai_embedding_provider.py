"""OpenAI-compatible provider request bounds."""

import asyncio
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock

import pytest

from relrag.config import Settings
from relrag.infrastructure.embedding import openai_provider
from relrag.infrastructure.embedding.provider_factory import create_embedding_provider


def test_openai_embedding_provider_uses_configured_timeout_and_retries(monkeypatch):
    client = Mock()
    constructor = Mock(return_value=client)
    monkeypatch.setattr(openai_provider, "AsyncOpenAI", constructor)

    provider = openai_provider.OpenAIEmbeddingProvider(
        "http://localhost:4000/v1",
        "local-test-key",
        "giga-embeddings",
        timeout_seconds=37.5,
        max_retries=0,
    )
    assert provider._client is client
    constructor.assert_called_once_with(
        base_url="http://localhost:4000/v1",
        api_key="local-test-key",
        timeout=37.5,
        max_retries=0,
        http_client=ANY,
    )


def test_embedding_request_bounds_load_from_environment(monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_TIMEOUT_SECONDS", "23.5")
    monkeypatch.setenv("EMBEDDING_API_MAX_RETRIES", "0")

    settings = Settings(_env_file=None)

    assert settings.embedding_api_timeout_seconds == 23.5
    assert settings.embedding_api_max_retries == 0


async def test_giga_refills_free_slots_before_the_first_batch_finishes():
    provider = openai_provider.OpenAIEmbeddingProvider("http://localhost", "key", "giga-embeddings")
    release = asyncio.Event()
    sixth_done = asyncio.Event()
    started = []
    active = peak = 0

    async def create(**kwargs):
        nonlocal active, peak
        values = kwargs["input"]
        started.append(values[0])
        active += 1
        peak = max(peak, active)
        try:
            if len(started) <= 5:
                await release.wait()
            elif len(started) == 6:
                await asyncio.sleep(0)
            else:
                sixth_done.set()
            return SimpleNamespace(
                data=[SimpleNamespace(index=i, embedding=[float(v)]) for i, v in enumerate(values)]
            )
        finally:
            active -= 1

    provider._client.embeddings.create = AsyncMock(side_effect=create)
    task = asyncio.create_task(provider.embed([str(i) for i in range(51)]))
    try:
        await asyncio.wait_for(sixth_done.wait(), timeout=1)
        assert peak == 6
        assert started == list(map(str, range(0, 51, 8)))
    finally:
        release.set()
        result = await task
    assert result == [[float(i)] for i in range(51)]
    for call in provider._client.embeddings.create.await_args_list:
        assert call.kwargs["extra_body"] == {"cache": {"no-cache": True, "no-store": True}}


async def test_settings_override_giga_and_ordinary_clients_do_not_send_cache_flags(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "giga-embeddings")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "2")
    monkeypatch.setenv("EMBEDDING_CONCURRENCY", "1")
    monkeypatch.setenv("EMBEDDING_LITELLM_BYPASS_CACHE", "false")
    provider = create_embedding_provider(Settings(_env_file=None, embedding_api_key="key"))
    ordinary = openai_provider.OpenAIEmbeddingProvider("http://localhost", "key", "other")
    for client, sizes in [(provider, [2, 1]), (ordinary, [3])]:

        async def create(*, model, input):
            return SimpleNamespace(
                data=[SimpleNamespace(index=i, embedding=[float(v)]) for i, v in enumerate(input)]
            )

        client._client.embeddings.create = AsyncMock(side_effect=create)
        await client.embed(["1", "2", "3"])
        assert [
            len(c.kwargs["input"]) for c in client._client.embeddings.create.await_args_list
        ] == sizes


async def test_failed_batch_cancels_siblings_and_releases_capacity():
    provider = openai_provider.OpenAIEmbeddingProvider(
        "http://localhost", "key", "giga-embeddings", batch_size=1, concurrency=2
    )
    cancelled = asyncio.Event()

    async def create(**kwargs):
        if kwargs["input"] == ["first"]:
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        raise TimeoutError()

    provider._client.embeddings.create = AsyncMock(side_effect=create)
    with pytest.raises(openai_provider.EmbeddingsUnavailable):
        await provider.embed(["first", "second", "third"])
    assert cancelled.is_set()
    assert provider._client.embeddings.create.await_count == 2


@pytest.mark.parametrize("option", ["embedding_concurrency", "embedding_batch_size"])
def test_batch_bounds(option):
    with pytest.raises(ValueError):
        Settings(_env_file=None, **{option: 0})


@pytest.mark.parametrize(
    ("timeout_seconds", "max_retries", "message"),
    [
        (0, 1, "timeout"),
        (-1, 1, "timeout"),
        (30, -1, "retries"),
    ],
)
def test_openai_embedding_provider_rejects_invalid_request_bounds(
    timeout_seconds, max_retries, message
):
    with pytest.raises(ValueError, match=message):
        openai_provider.OpenAIEmbeddingProvider(
            "http://localhost:4000/v1",
            "local-test-key",
            "giga-embeddings",
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
