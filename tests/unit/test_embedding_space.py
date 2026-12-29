"""A model alias and a vector length alone are not a stable embedding space."""
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from relrag.application.dto.document_dto import DocumentCreateInput
from relrag.application.use_cases.document.load_document import LoadDocumentUseCase
from relrag.config import Settings
from relrag.domain.entities import Configuration
from relrag.domain.value_objects import ChunkingStrategy
from relrag.infrastructure.chunking.recursive_chunker import RecursiveChunker
from relrag.infrastructure.persistence.postgres import chunk_repository, index_state


def settings(**options):
    return Settings(_env_file=None, embedding_model="alias", **options)


def test_same_alias_new_revision_and_rollback(monkeypatch):
    original = settings()
    pinned = settings(embedding_model_revision="weights-17")
    changed = settings(embedding_model_revision="weights-18")
    other_input = settings(embedding_model_revision="weights-17", embedding_document_prefix="text: ")
    assert original.accept_legacy_embeddings
    assert not pinned.accept_legacy_embeddings
    assert not settings(embedding_document_prefix="text: ").accept_legacy_embeddings
    assert len({s.embedding_space for s in (original, pinned, changed, other_input)}) == 4
    assert pinned.memory_space == other_input.memory_space != changed.memory_space
    current = pinned.model_copy(update={"embedding_query_instruction": "New", "embedding_concurrency": 3})
    assert current.embedding_space == pinned.embedding_space
    assert pinned.model_copy(update={"embedding_model": "v2"}).embedding_space != pinned.embedding_space
    assert pinned.model_copy(update={"embedding_dimensions": 1024}).embedding_space != pinned.embedding_space
    assert pinned.model_copy(update={"embedding_provider": "hashing"}).embedding_space != pinned.embedding_space
    identity = uuid4()

    def fingerprint_inputs(config):
        monkeypatch.setattr(index_state, "get_settings", lambda: config)
        return index_state._params(identity)

    assert fingerprint_inputs(original)["model"] == "alias"
    old = fingerprint_inputs(pinned)
    assert old != fingerprint_inputs(changed)
    assert old != fingerprint_inputs(other_input)
    assert old == fingerprint_inputs(current)
    assert old == fingerprint_inputs(settings(embedding_model_revision="weights-17"))


@pytest.mark.parametrize("revision", ["  ", "bad\nvalue", "x" * 257])
def test_revision_is_an_explicit_identifier(revision):
    with pytest.raises(ValidationError):
        settings(embedding_model_revision=revision)


@pytest.mark.parametrize("dimensions", [1024, 2048])
@pytest.mark.parametrize("mode", ["vector", "hybrid"])
async def test_mixed_scope_stops_before_lexical_fallback(monkeypatch, mode, dimensions):
    collection = uuid4()
    cfg = settings(embedding_model_revision="r1", embedding_dimensions=dimensions)
    monkeypatch.setattr(chunk_repository, "get_settings", lambda: cfg)
    calls = []

    async def execute(sql, args=()):
        calls.append((sql, args))
        rows = []
        if "SELECT col.id, col.text_search_config" in sql:
            rows = [(collection, "simple", dimensions)]
        elif "AS small_scope" in sql:
            return SimpleNamespace(fetchone=AsyncMock(return_value=(True,)))
        elif "embedding_space" in sql:
            rows = [(None,) * 7]
        return SimpleNamespace(fetchall=AsyncMock(return_value=rows))

    repo = chunk_repository.PostgresChunkRepository(SimpleNamespace(execute=execute))
    with pytest.raises(chunk_repository.EmbeddingSpaceMismatch):
        await repo.search(
            [0.1] * dimensions, collection_id=collection, query_fts="example",
            retrieval_mode=mode, property_filters={"knowledge_id": "allowed-kb"},
        )
    query, args = calls[-1]
    assert "embedding_space" in query and "LATERAL" in query and "vector_dims" in query
    assert cfg.embedding_space in args and args.count(["allowed-kb"]) == 4
    assert query.count("%s") == len(args)
    calls.clear()
    await repo.search([], collection_id=collection, query_fts="example", retrieval_mode="fts")
    assert all("embedding_space" not in sql for sql, _ in calls)


async def test_tag_is_saved_with_chunks(monkeypatch):
    cfg = settings(embedding_model_revision="weights-v2")
    monkeypatch.setattr(chunk_repository, "get_settings", lambda: cfg)
    conn = MagicMock()
    conn.execute = AsyncMock()
    conn.execute.return_value.rowcount = 1
    conn.cursor.return_value.__aenter__.return_value.executemany = AsyncMock()
    repo = chunk_repository.PostgresChunkRepository(conn)
    pack = uuid4()
    item = SimpleNamespace(id=uuid4(), content="text", pack_id=pack, embedding=[1.0],
                           position=0, source_location=None)
    await repo.create_batch([item])
    query, args = conn.execute.await_args_list[0].args
    assert "UPDATE pack" in query and "embedding_space" in query and "NOT EXISTS" in query
    assert cfg.embedding_space in args and [pack] in args
    conn.execute.return_value.rowcount = 0
    with pytest.raises(chunk_repository.EmbeddingSpaceMismatch):
        await repo.create_batch([item])


async def test_prefix_affects_document_vectors_only():
    collection = uuid4()
    db = AsyncMock()
    db.configurations.get_by_collection_id.return_value = Configuration(
        uuid4(), ChunkingStrategy.RECURSIVE, "alias", 1024, 64, 8
    )
    db.documents.get_by_source_hash.return_value = None
    provider = AsyncMock()
    provider.embed.return_value = [[0.5] * 1024]

    @asynccontextmanager
    async def transaction():
        yield db

    loader = LoadDocumentUseCase(
        transaction, AsyncMock(), RecursiveChunker(), provider, document_prefix="passage: "
    )
    doc = await loader.execute("owner", DocumentCreateInput(collection, "Original", {}))
    provider.embed.assert_awaited_once_with(["passage: Original"])
    [chunk] = db.chunks.create_batch.await_args.args[0]
    assert doc.content == chunk.content == "Original"


async def test_stale_duplicate_cannot_be_linked():
    from relrag.infrastructure.persistence.postgres.pack_repository import PostgresPackRepository

    db = AsyncMock()
    db.execute.return_value.fetchone.return_value = None
    with pytest.raises(chunk_repository.EmbeddingSpaceMismatch):
        await PostgresPackRepository(db).add_to_collection(uuid4(), uuid4())
    db.execute.assert_awaited_once()
    sql = db.execute.await_args.args[0]
    assert "embedding_space" in sql and "FOR SHARE" in sql and "INSERT" not in sql


@pytest.mark.parametrize("resource", ["vector_stores", "collections"])
def test_mismatch_is_actionable_http_conflict(monkeypatch, resource):
    from falcon.testing import TestClient

    from relrag import main
    from relrag.application.use_cases.search.hybrid_search import HybridSearchUseCase

    pool = MagicMock(open=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(main, "get_settings", lambda: settings(embedding_provider="hashing"))
    monkeypatch.setattr(main, "create_pool", lambda _: pool)
    monkeypatch.setattr(
        HybridSearchUseCase, "execute", AsyncMock(side_effect=chunk_repository.EmbeddingSpaceMismatch)
    )
    response = TestClient(main.create_relrag_app()).simulate_post(
        f"/v1/{resource}/{uuid4()}/search", json={"query": "test"}
    )
    assert response.status_code == 409
    if resource == "vector_stores":
        assert response.json["error"] == "embedding_space_mismatch"
        assert "reindex" in response.json["detail"].lower()
    else:
        assert response.json["error"]["code"] == "embedding_space_mismatch"
        assert "reindex" in response.json["error"]["message"].lower()
