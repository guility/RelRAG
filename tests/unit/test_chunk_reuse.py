"""A new upload can borrow vectors, never citation IDs or old source locations."""

from contextlib import asynccontextmanager
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from openpyxl import Workbook

from relrag.application.dto.document_dto import DocumentCreateInput
from relrag.application.index_timing import indexing_operation
from relrag.application.use_cases.document.load_document import (
    IndexSource,
    LoadDocumentUseCase,
    SourceConflict,
)
from relrag.config import get_settings
from relrag.domain.entities import Configuration
from relrag.domain.value_objects import ChunkingStrategy
from relrag.infrastructure.chunking.recursive_chunker import RecursiveChunker
from relrag.infrastructure.document_parsers.registry import parse_file
from relrag.infrastructure.embedding.openai_provider import OpenAIEmbeddingProvider
from relrag.infrastructure.persistence.postgres.unit_of_work import PostgresUnitOfWork


@pytest.fixture
def upload():
    db = AsyncMock()
    db.configurations.get_by_collection_id.return_value = Configuration(
        uuid4(), ChunkingStrategy.RECURSIVE, "giga-embeddings", 1024, 128, 8
    )
    db.documents.get_by_source_hash.return_value = None
    db.reusable_chunks.return_value = {}
    provider = OpenAIEmbeddingProvider("http://localhost", "test", "giga-embeddings", batch_size=8)
    provider._batch = AsyncMock(side_effect=lambda texts: [[0.1] * 1024] * len(texts))

    @asynccontextmanager
    async def transaction():
        yield db

    loader = LoadDocumentUseCase(
        transaction, AsyncMock(), RecursiveChunker(), provider, document_prefix="passage: "
    )
    collection = uuid4()

    async def run(raw, name="test.xlsx", *, reindex=False):
        parsed = parse_file(raw, name)
        data = DocumentCreateInput(collection, parsed.text, {}, source_segments=parsed.source_segments)
        source = IndexSource(uuid4(), "v", b"a" * 32)
        with indexing_operation("s3", 1) as timing:
            await loader.execute("worker", data, source=source, reindex=reindex)
        return timing, db.chunks.create_batch.await_args.args[0]

    return run, db, provider._batch


def table(change=False):
    book = Workbook()
    for i in range(1, 1001):
        book.active.append([i, "changed" if change and i == 301 else "value"])
    data = BytesIO()
    book.save(data)
    return data.getvalue()


async def test_one_edit_embeds_only_one_of_1000_rows(upload):
    run, db, batch = upload
    _, previous = await run(table())
    assert len(previous) == 1000 and batch.await_count == 125
    db.reusable_chunks.return_value = {chunk.content: chunk.id for chunk in previous}
    batch.reset_mock()
    timing, fresh = await run(table(change=True))
    assert len(fresh) == 1 and fresh[0].position == 300
    assert fresh[0].source_location["range"] == "A301:B301"
    batch.assert_awaited_once_with(["passage: " + fresh[0].content])
    copies = db.copy_vectors.await_args.args[-1]
    assert [row.position for row in copies] == [i for i in range(1000) if i != 300]
    assert timing.chunks == 1000 and timing.reuse_ratio == 0.999


async def test_duplicate_passages_keep_their_new_locations_without_calling_provider(upload):
    run, db, batch = upload
    donor = uuid4()
    db.reusable_chunks.return_value = {"repeat": donor}
    timing, fresh = await run(b"repeat\n\nrepeat", "test.txt")
    batch.assert_not_awaited()
    assert fresh == [] and timing.reuse_ratio == 1
    copies = db.copy_vectors.await_args.args[-1]
    assert [row.id for row in copies] == [donor, donor]
    assert [row.source_location["block"] for row in copies] == [1, 2]


async def test_moving_a_row_changes_the_model_input(upload):
    run, db, batch = upload
    _, old = await run(b"x,y\n", "test.csv")
    db.reusable_chunks.return_value = {old[0].content: old[0].id}
    batch.reset_mock()
    _, fresh = await run(b"new,row\nx,y\n", "test.csv")
    assert len(fresh) == 2 and fresh[1].source_location["range"] == "A2:B2"
    db.copy_vectors.assert_not_called()


async def test_repair_does_not_consult_donors(upload):
    run, db, batch = upload
    db.reusable_chunks.return_value = {"repeat": uuid4()}
    await run(b"repeat", "test.txt", reindex=True)
    batch.assert_awaited_once_with(["passage: repeat"])
    db.reusable_chunks.assert_not_called()


async def test_wrong_size_new_vectors_abort_before_any_copy(upload):
    run, db, batch = upload
    db.reusable_chunks.return_value = {"repeat": uuid4()}
    batch.side_effect = lambda texts: [[0.1]]
    with pytest.raises(ValueError, match="dimension"):
        await run(b"repeat\n\nnew", "test.txt")
    db.copy_vectors.assert_not_called()
    db.publish_extraction.assert_not_called()


async def test_no_probe_for_unpinned_model_or_prefix_mismatch(monkeypatch):
    settings = get_settings()
    db = PostgresUnitOfWork(None)
    db._conn = AsyncMock()
    source = IndexSource(uuid4(), "v", b"a" * 32)
    monkeypatch.setattr(settings, "embedding_model_revision", "")
    assert not await db.reusable_chunks(source, uuid4(), settings.embedding_document_prefix)
    monkeypatch.setattr(settings, "embedding_model_revision", "r1")
    assert not await db.reusable_chunks(source, uuid4(), settings.embedding_document_prefix + "changed")
    db._conn.execute.assert_not_called()


async def test_concurrent_change_rolls_back_instead_of_publishing_a_partial_pack(monkeypatch):
    from relrag.application.ports.repositories.chunk_repository import ChunkIdentity

    monkeypatch.setattr(get_settings(), "embedding_model_revision", "r1")
    db = PostgresUnitOfWork(None)
    db._conn = AsyncMock()
    db._conn.execute.return_value = SimpleNamespace(rowcount=0)
    source = IndexSource(uuid4(), "v", b"a" * 32)
    with pytest.raises(SourceConflict):
        await db.copy_vectors(source, uuid4(), uuid4(), [ChunkIdentity(uuid4(), 0, "text", {"block": 1})])
