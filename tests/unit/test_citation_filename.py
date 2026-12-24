"""A deduplicated document can have different upload names in different knowledge bases."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.application.use_cases.search.hybrid_search import HybridSearchInput, HybridSearchUseCase
from relrag.infrastructure.persistence.postgres.chunk_repository import PostgresChunkRepository


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scoped, removed", [(True, False), (False, False), (True, True), (False, True)]
)
async def test_search_pairs_filename_with_the_reference_in_the_selected_knowledge_base(
    scoped, removed
):
    collection, document = uuid4(), uuid4()
    props = {"source_file_name": "first.pdf", "external_ref_id": "file-1"}

    async def execute(sql, params=()):
        rows = []
        if "SELECT col.id" in sql:
            rows = [(collection, "simple", 2048)]
        elif "WITH vector_candidates" in sql:
            rows = [(uuid4(), uuid4(), document, "text", 0.9, props, {"page": 2})]
        elif "SELECT DISTINCT ON (document_id)" in sql:
            expected = ([document], [collection])
            if scoped:
                expected += (["second"], ["second"])
            assert params == expected
            assert "display_name" in sql and "state = 'ready'" in sql
            if not removed:
                rows = [(document, "file-2", "second.pdf")]
        return SimpleNamespace(fetchall=AsyncMock(return_value=rows))

    @asynccontextmanager
    async def factory():
        yield SimpleNamespace(
            configurations=SimpleNamespace(
                get_by_collection_id=AsyncMock(
                    return_value=SimpleNamespace(embedding_dimensions=2048)
                )
            ),
            chunks=PostgresChunkRepository(SimpleNamespace(execute=execute)),
        )

    service = HybridSearchUseCase(
        factory,
        SimpleNamespace(resolve_search_scope=AsyncMock(return_value=[collection])),
        SimpleNamespace(embed=AsyncMock(return_value=[[0.1] * 2048])),
    )
    request = HybridSearchInput(
        collection,
        "text",
        retrieval_mode="vector",
        filters={"knowledge_id": {"eq": "second"}} if scoped else None,
    )
    hits = await service.execute("reader", request)
    if removed:
        if scoped:
            assert not hits
        else:
            assert hits[0].metadata == {} and hits[0].document_title is None
        return
    [hit] = hits
    assert hit.metadata["external_ref_id"] == "file-2"
    assert hit.metadata["source_file_name"] == hit.document_title == "second.pdf"
