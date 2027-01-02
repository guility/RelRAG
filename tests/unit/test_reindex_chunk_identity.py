"""A citation should keep identifying exactly the same source passage after reindex."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.application.dto.document_dto import DocumentCreateInput
from relrag.application.use_cases.document.load_document import LoadDocumentUseCase
from relrag.domain.entities import Configuration
from relrag.domain.value_objects import ChunkingStrategy, SourceSegment
from relrag.infrastructure.chunking.recursive_chunker import RecursiveChunker
from relrag.infrastructure.persistence.postgres.chunk_repository import PostgresChunkRepository


@pytest.mark.parametrize("anchored", [True, False])
async def test_reindex_keeps_only_unchanged_passage_ids(fake_uow, mock_permission_checker, anchored):
    @asynccontextmanager
    async def transaction():
        yield fake_uow

    collection_id = uuid4()
    fake_uow.configurations.add_for_collection(
        collection_id, Configuration(uuid4(), ChunkingStrategy.RECURSIVE, "model", 1024, 64, 8)
    )
    provider = AsyncMock()
    loader = LoadDocumentUseCase(transaction, mock_permission_checker, RecursiveChunker(), provider)

    async def index(parts, *, reindex=False):
        text = ""
        segments = []
        for part, page in parts:
            location = {"type": "pdf_page", "page": page}
            segments.append(SourceSegment(len(text), len(text) + len(part), location))
            text += part + "\n"
        request = DocumentCreateInput(
            collection_id, text, {}, source_hash=b"same-file", source_segments=segments if anchored else None
        )
        provider.embed.return_value = [[0.5 if reindex else 0.1] * 1024 for _ in parts]
        doc = await loader.execute("writer", request, reindex=reindex)
        [pack], _ = await fake_uow.packs.list(document_id=doc.id)
        return await fake_uow.chunks.get_by_pack_id(pack.id)

    before = [("keep", 1), ("old", 2), ("same", 3), ("move", 4)]
    after = [("keep", 1), ("new", 2), ("same", 9), ("extra", 4), ("move", 4)]
    old = await index(before if anchored else before[:1])
    new = await index(after if anchored else after[:1], reindex=True)

    assert new[0].id == old[0].id
    assert new[0].pack_id == old[0].pack_id
    assert {c.id for c in new[1:]}.isdisjoint(c.id for c in old)
    assert provider.embed.await_count == 2
    assert all(c.embedding == [0.5] * 1024 for c in new)
    assert len(new) == (len(after) if anchored else 1)


async def test_delete_returns_passage_identity_in_one_query_without_vectors():
    db, pack_id = AsyncMock(), uuid4()
    rows = [(uuid4(), 8, "passage", {"page": 7}), (uuid4(), 1, "earlier", None)]
    db.execute.return_value.fetchall.return_value = rows
    deleted = await PostgresChunkRepository(db).delete_by_pack_id(pack_id)
    db.execute.assert_awaited_once()
    query, args = db.execute.await_args.args
    assert args == (pack_id,)
    assert "DELETE FROM chunk WHERE pack_id = %s RETURNING id, position, content, source_location" in query
    assert "embedding" not in query
    assert deleted == rows
