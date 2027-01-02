"""Rebuild a live reference through the real transactional publication boundary."""

from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.application.dto.document_dto import DocumentCreateInput
from relrag.application.use_cases.document.load_document import (
    IndexSource,
    LoadDocumentUseCase,
    SourceConflict,
)
from relrag.domain.entities import Configuration, Document, Pack
from relrag.domain.value_objects import ChunkingStrategy
from relrag.infrastructure.chunking.recursive_chunker import RecursiveChunker
from relrag.infrastructure.document_parsers.registry import parse_file
from relrag.infrastructure.persistence.postgres import unit_of_work as postgres


@pytest.fixture
def prepared(monkeypatch):
    now = datetime.now(UTC)
    doc = Document(uuid4(), "old", b"h" * 32, now, now)
    pack = Pack(uuid4(), doc.id, now, now)
    data = parse_file(b"Updated paragraph", "upload.txt")
    request = DocumentCreateInput(
        uuid4(), data.text, {}, source_hash=doc.source_hash, source_segments=data.source_segments
    )
    source = IndexSource(uuid4(), "v1", b"x" * 32, b"preview", str(uuid4()), doc.id)
    db, permissions, provider = AsyncMock(), AsyncMock(), AsyncMock()
    db.execute.return_value.fetchone.return_value = (source.file_id,)
    provider.embed.return_value = [[0.25] * 1024]
    permissions.check.return_value = True

    # Keep commit/rollback assertions scoped to the final publication, independent
    # of the short lookup transaction completed before computing embeddings.
    lookup = AsyncMock()
    connections = iter((lookup, db))

    @asynccontextmanager
    async def connection():
        yield next(connections)

    monkeypatch.setattr(postgres, "register_vector_async", AsyncMock())
    repos = SimpleNamespace()
    for name in ("Document", "Pack", "Configuration", "Chunk"):
        repo = AsyncMock()
        setattr(repos, name.lower(), repo)
        monkeypatch.setattr(postgres, f"Postgres{name}Repository", lambda _, repo=repo: repo)
    repos.document.get_by_source_hash.return_value = doc
    repos.document.get_by_id.return_value = doc
    repos.chunk.delete_by_pack_id.return_value = []
    repos.pack.list.return_value = ([pack], None)
    repos.configuration.get_by_collection_id.return_value = Configuration(
        uuid4(), ChunkingStrategy.RECURSIVE, "giga-embeddings", 1024, 500, 15
    )
    factory = postgres.create_uow_factory(SimpleNamespace(connection=connection))
    loader = LoadDocumentUseCase(factory, permissions, RecursiveChunker(), provider)

    async def rebuild(ref=source):
        return await loader.execute("worker", request, source=ref, reindex=True)

    return SimpleNamespace(rebuild=rebuild, db=db, lookup=lookup, repo=repos, provider=provider, source=source)


async def test_refresh_updates_vectors_and_preview_in_one_transaction(prepared):
    state = prepared
    doc = await state.rebuild()
    assert doc.id == state.source.document_id
    state.repo.document.create.assert_not_called()
    state.repo.pack.create.assert_not_called()
    [chunk] = state.repo.chunk.create_batch.await_args.args[0]
    state.repo.chunk.delete_by_pack_id.assert_awaited_once_with(chunk.pack_id)
    assert chunk.content == doc.content and chunk.embedding == [0.25] * 1024
    assert chunk.source_location["block"] == 1
    sql, params = state.db.execute.await_args_list[-2].args
    receipt, bind = state.db.execute.await_args.args
    assert "index_operation_id" in receipt and bind["job"] is None
    assert "SET index_fingerprint" in receipt and bind["file"] == state.source.file_id
    assert "OpenWebUI-Knowledge-Ids" in sql and state.source.knowledge_id in params
    assert state.source.preview in params and state.source.version in params
    state.lookup.commit.assert_awaited_once()
    state.db.commit.assert_awaited_once()


async def test_embedding_contract_failure_precedes_replacement(prepared):
    prepared.provider.embed.return_value = [[]]
    with pytest.raises(ValueError, match="dimension mismatch"):
        await prepared.rebuild()
    prepared.repo.document.update.assert_not_called()
    prepared.repo.chunk.delete_by_pack_id.assert_not_called()
    prepared.lookup.commit.assert_awaited_once()
    prepared.db.commit.assert_not_called()


async def test_reference_swapped_before_loading(prepared):
    with pytest.raises(SourceConflict):
        await prepared.rebuild(replace(prepared.source, document_id=uuid4()))
    prepared.provider.embed.assert_not_called()
    prepared.lookup.commit.assert_not_called()
    prepared.db.commit.assert_not_called()


async def test_removed_membership_during_embedding_rolls_back_replacement(prepared):
    # Collection and pack still exist. Only the final membership check fails.
    prepared.db.execute.return_value.fetchone.side_effect = [(uuid4(),), (uuid4(),), None]
    with pytest.raises(SourceConflict):
        await prepared.rebuild()
    prepared.repo.chunk.create_batch.assert_awaited_once()
    prepared.db.rollback.assert_awaited()
    prepared.db.commit.assert_not_called()


@pytest.mark.parametrize("owned", [True, False])
async def test_job_completion_and_index_are_atomic(prepared, owned):
    claim = (42, datetime.now(UTC))
    source = replace(prepared.source, reindex_claim=claim)
    prepared.db.execute.return_value.fetchone.side_effect = [
        (uuid4(),),
        (uuid4(),),
        (source.file_id,),
        (42,) if owned else None,
    ]
    if owned:
        await prepared.rebuild(source)
        prepared.db.commit.assert_awaited_once()
    else:
        with pytest.raises(SourceConflict):
            await prepared.rebuild(source)
        prepared.db.rollback.assert_awaited()
        prepared.db.commit.assert_not_called()
    prepared.repo.chunk.create_batch.assert_awaited_once()
    receipt, bind = prepared.db.execute.await_args_list[-2].args
    assert "SELECT operation_id FROM s3_reindex_job" in receipt and bind["job"] == claim[0]
    sql, args = prepared.db.execute.await_args.args
    assert "UPDATE s3_reindex_job SET status=200" in sql and "status IS NULL" in sql
    assert "claimed_at=%s" in sql and "lease_until > clock_timestamp()" in sql
    assert args[:2] == claim and source.file_id in args and source.knowledge_id in args


async def test_reindex_pins_restored_identity_even_with_same_bytes(prepared):
    repo = prepared.repo.document
    restored = repo.get_by_source_hash.return_value
    repo.get_by_id.return_value = restored
    repo.get_by_source_hash.return_value = replace(restored, id=uuid4())
    assert (await prepared.rebuild()).id == restored.id
    repo.get_by_source_hash.assert_not_awaited()
    assert [call.args for call in repo.get_by_id.await_args_list] == [(restored.id,)] * 2


async def test_reindex_rejects_changed_hash_at_publication(prepared):
    repo = prepared.repo.document
    original = repo.get_by_source_hash.return_value
    repo.get_by_id.side_effect = [original, replace(original, source_hash=b"z" * 32)]
    with pytest.raises(SourceConflict):
        await prepared.rebuild()
    prepared.repo.chunk.create_batch.assert_not_called()
