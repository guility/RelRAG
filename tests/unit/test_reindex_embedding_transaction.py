"""Publication must not pin a PostgreSQL connection across the embedding request."""

from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.application.dto.document_dto import DocumentCreateInput
from relrag.application.use_cases.document.load_document import LoadDocumentUseCase, SourceConflict
from relrag.domain.entities import Configuration, Document, Pack
from relrag.domain.exceptions import PermissionDenied
from relrag.domain.value_objects import ChunkingStrategy
from relrag.infrastructure.chunking.recursive_chunker import RecursiveChunker
from relrag.infrastructure.persistence.postgres.unit_of_work import PostgresUnitOfWork


@pytest.fixture
def indexing():
    now = datetime.now(UTC)
    data = DocumentCreateInput(uuid4(), "New text", {}, source_hash=b"h" * 32)
    original = Document(uuid4(), "Previous text", data.source_hash, now, now)
    pack = Pack(uuid4(), original.id, now, now)
    config = Configuration(uuid4(), ChunkingStrategy.RECURSIVE, "model", 1024, 64, 8)
    permissions, provider, db = AsyncMock(), AsyncMock(), AsyncMock()
    permissions.check.return_value = True
    provider.embed.return_value = [[0.5] * 1024]
    db.configurations.get_by_collection_id.return_value = config
    db.documents.get_by_source_hash.return_value = original
    db.chunks.delete_by_pack_id.return_value = []
    db.packs.list.return_value = ([pack], None)
    events = []

    @asynccontextmanager
    async def transaction():
        events.append("enter")
        try:
            yield db
        finally:
            events.append("exit")

    loader = LoadDocumentUseCase(transaction, permissions, RecursiveChunker(), provider)

    async def run(reindex=True):
        return await loader.execute("writer", data, reindex=reindex)

    return SimpleNamespace(
        run=run, db=db, provider=provider, permissions=permissions, events=events,
        data=data, doc=original, pack=pack, config=config,
    )


@pytest.mark.parametrize("reindex", [True, False])
async def test_embedding_runs_between_transactions(indexing, reindex):
    state = indexing
    if not reindex:
        state.db.documents.get_by_source_hash.return_value = None

    async def embed(texts):
        state.events.append("embed")
        return [[0.5] * 1024]

    state.provider.embed.side_effect = embed
    await state.run(reindex)
    assert state.events == ["enter", "exit", "embed", "enter", "exit"]
    state.db.lock_index_target.assert_awaited_once()
    state.db.chunks.create_batch.assert_awaited_once()


@pytest.mark.parametrize("change", ["model", "strategy_size", "configuration", "document", "removed", "pack"])
async def test_stale_work_cannot_replace_index(indexing, change):
    state = indexing
    db = state.db

    async def embed(texts):
        if change == "model":
            db.configurations.get_by_collection_id.return_value = replace(state.config, embedding_model="another")
        elif change == "strategy_size":
            db.configurations.get_by_collection_id.return_value = replace(state.config, chunk_size=512)
        elif change == "configuration":
            db.configurations.get_by_collection_id.return_value = None
        elif change == "document":
            db.documents.get_by_source_hash.return_value = replace(
                state.doc, updated_at=state.doc.updated_at + timedelta(seconds=2)
            )
        elif change == "removed":
            db.documents.get_by_source_hash.return_value = None
        else:
            db.packs.list.return_value = ([replace(state.pack, id=uuid4())], None)
        return [[0.5] * 1024]

    state.provider.embed.side_effect = embed
    with pytest.raises(SourceConflict):
        await state.run()
    db.documents.update.assert_not_called()
    db.chunks.delete_by_pack_id.assert_not_called()
    db.chunks.create_batch.assert_not_called()


async def test_write_permission_revoked_while_embedding(indexing):
    indexing.permissions.check.side_effect = [True, False]
    with pytest.raises(PermissionDenied):
        await indexing.run()
    indexing.db.documents.update.assert_not_called()
    indexing.db.chunks.delete_by_pack_id.assert_not_called()


async def test_concurrent_first_ingest_reuses_the_winner(indexing):
    state = indexing
    state.db.documents.get_by_source_hash.side_effect = [None, state.doc]
    doc = await state.run(reindex=False)
    assert doc.id == state.doc.id
    state.db.packs.add_to_collection.assert_awaited_once_with(state.pack.id, state.data.collection_id)
    state.db.documents.create.assert_not_called()
    state.db.chunks.create_batch.assert_not_called()


async def test_lock_also_serializes_first_publication_before_a_document_exists(indexing):
    uow = PostgresUnitOfWork(None)
    uow._conn = AsyncMock()
    await uow.lock_index_target(indexing.data.collection_id, indexing.data.source_hash, None)
    calls = uow._conn.execute.await_args_list
    sql = [call.args[0] for call in calls]
    assert "pg_advisory_xact_lock" in sql[0]
    assert any("configuration" in q and "FOR SHARE" in q for q in sql)
    assert any("document" in q and "FOR UPDATE" in q for q in sql)
    assert indexing.data.source_hash.hex() in calls[0].args[1][0]


async def test_first_ingest_and_reuse_report_distinct_stages(indexing, caplog):
    import json
    import logging

    caplog.set_level(logging.INFO, logger="relrag.application.index_timing")
    indexing.db.documents.get_by_source_hash.side_effect = [None, None, indexing.doc]
    await indexing.run(reindex=False)
    await indexing.run(reindex=False)
    fresh, reused = [
        json.loads(r.getMessage().removeprefix("index_timing "))
        for r in caplog.records if r.name == "relrag.application.index_timing"
    ]
    assert fresh["operation_id"] != reused["operation_id"]
    assert fresh["chunks"] == 1 and fresh["vector_reuse_ratio"] == 0
    assert {"chunk", "embed", "validate", "postgres_write", "publish"} <= fresh["stages_ms"].keys()
    assert reused["vector_reuse_ratio"] == 1
    assert "embed" not in reused["stages_ms"]
    assert indexing.data.content not in json.dumps([fresh, reused])
