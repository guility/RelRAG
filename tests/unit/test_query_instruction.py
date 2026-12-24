"""Keep Giga retrieval instructions out of indexing and lexical search."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.application.use_cases.search.hybrid_search import (
    HybridSearchInput,
    HybridSearchUseCase,
)
from relrag.config import Settings
from relrag.infrastructure.embedding.provider_factory import create_embedding_provider


def test_query_instruction_is_model_specific_and_can_be_disabled(monkeypatch):
    monkeypatch.setenv("EMBEDDING_QUERY_INSTRUCTION", "  Find relevant passages.  ")
    settings = Settings(
        _env_file=None, embedding_provider="openai", embedding_model="giga-embeddings"
    )
    assert settings.embedding_query_prefix == "Instruct: Find relevant passages.\nQuery: "
    assert not settings.model_copy(update={"embedding_provider": "hashing"}).embedding_query_prefix
    assert not settings.model_copy(update={"embedding_model": "another"}).embedding_query_prefix
    monkeypatch.setenv("EMBEDDING_QUERY_INSTRUCTION", "")
    assert not Settings(_env_file=None, embedding_model="giga-embeddings").embedding_query_prefix


@pytest.mark.parametrize("mode", ["hybrid", "vector", "fts", "trigram"])
async def test_only_vector_query_receives_instruction(monkeypatch, mode):
    monkeypatch.delenv("EMBEDDING_QUERY_INSTRUCTION", raising=False)
    settings = Settings(
        _env_file=None,
        embedding_provider="openai",
        embedding_model="giga-embeddings",
        embedding_api_key="test",
    )
    provider = create_embedding_provider(settings)
    create = AsyncMock(
        return_value=SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.1] * 1024)])
    )
    monkeypatch.setattr(provider._client.embeddings, "create", create)
    query = "Где находится Байкал?"
    await provider.embed([query])
    assert create.await_args.kwargs["input"] == [query]
    create.reset_mock()

    collection = uuid4()
    permissions = AsyncMock()
    permissions.resolve_search_scope.return_value = [collection]
    uow = AsyncMock()
    uow.configurations.get_by_collection_id.return_value = SimpleNamespace(
        embedding_dimensions=1024
    )
    uow.chunks.search.return_value = []

    @asynccontextmanager
    async def factory():
        yield uow

    search = HybridSearchUseCase(
        factory, permissions, provider, query_prefix=settings.embedding_query_prefix
    )
    await search.execute("alice", HybridSearchInput(collection, query, retrieval_mode=mode))
    assert uow.chunks.search.await_args.kwargs["query_fts"] == query
    if mode in {"fts", "trigram"}:
        create.assert_not_awaited()
    else:
        assert create.await_args.kwargs["input"] == [
            "Instruct: Найди фрагменты текста, содержащие ответ на вопрос.\nQuery: " + query
        ]
        await search.execute(
            "alice",
            HybridSearchInput(collection, query, retrieval_mode=mode, use_query_instruction=False),
        )
        assert create.await_args.kwargs["input"] == [query]
        await search.execute("bob", HybridSearchInput(collection, query, retrieval_mode=mode))
        assert create.await_args.kwargs["input"] == [settings.embedding_query_prefix + query]
    await provider._client.close()
