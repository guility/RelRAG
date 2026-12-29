"""A deduplicated document can have different upload names in different knowledge bases."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.application.use_cases.search.hybrid_search import HybridSearchInput, HybridSearchUseCase
from relrag.infrastructure.persistence.postgres.chunk_repository import (
    PostgresChunkRepository,
    _build_property_filter_conditions,
)


def test_reference_without_knowledge_id_remains_an_ordinary_property():
    [condition], params = _build_property_filter_conditions(
        {"external_ref_id": {"eq": "other-app"}}, [uuid4()]
    )
    assert "FROM property pr" in condition
    assert params == ["external_ref_id", "other-app"]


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
        elif "AS small_scope" in sql:
            return SimpleNamespace(fetchone=AsyncMock(return_value=(False,)))
        elif "WITH vector_candidates" in sql:
            rows = [(uuid4(), uuid4(), document, "text", 0.9, props, {"page": 2})]
        elif "SELECT DISTINCT ON (document_id)" in sql:
            ids = ["second"] if scoped else []
            if scoped:
                assert params == ([document], [collection], ids, ids, True, [])
                assert "AND (metadata->'OpenWebUI-Knowledge-Ids' ?| %s" in sql
                assert "OR metadata->>'OpenWebUI-Knowledge-Id' = ANY(%s))" in sql
            else:
                assert params == ([document], [collection], True, [])
                assert "NOT COALESCE" in sql and "OpenWebUI-File-Id" in sql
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


@pytest.mark.parametrize("mode", ["vector", "hybrid", "fts", "trigram"])
@pytest.mark.parametrize("removed", [False, True])
async def test_file_binding_is_scoped_before_ranking_and_at_citation(mode, removed):
    collection, document, pack, chunk = uuid4(), uuid4(), uuid4(), uuid4()
    props = {"source_file_name": "first.pdf", "external_ref_id": "first"}
    channels = set()

    async def execute(sql, params=()):
        rows = []
        if "SELECT col.id" in sql:
            rows = [(collection, "simple", 1024)]
        elif "AS small_scope" in sql:
            return SimpleNamespace(fetchone=AsyncMock(return_value=(True,)))
        elif "FROM chunk c" in sql:
            channel = (
                "vector"
                if "embedding_space" in sql
                else "fts"
                if "ts_rank_cd" in sql
                else "trigram"
            )
            channels.add(channel)
            copies = 2 if channel == "vector" else 1
            if channel == "vector":
                # A global ANN scan with a bounded budget can miss a rare file.
                assert "ORDER BY channel_score DESC" in sql
            assert sql.count("%s") == len(params)
            assert sql.count("FROM logical_file lf") == copies
            assert sql.count("lf.external_ref_id = ANY(%s)") == copies
            assert sql.count("OpenWebUI-Knowledge-Ids") == copies
            assert sql.count("lf.deleted_at IS NULL") == copies
            assert "s3_external_file_tombstone" in sql
            assert params.count(["second"]) == copies and "external_ref_id" not in params
            rows = [(chunk, pack, document, "text", 0.9, props, {"page": 2})]
        elif "SELECT DISTINCT ON (document_id)" in sql:
            assert params == ([document], [collection], ["kb"], ["kb"], False, ["second"])
            assert "external_ref_id = ANY(%s)" in sql and "s3_external_file_tombstone" in sql
            if not removed:
                rows = [(document, "second", "second.pdf")]
        return SimpleNamespace(fetchall=AsyncMock(return_value=rows))

    results = await PostgresChunkRepository(SimpleNamespace(execute=execute)).search(
        [0.1] * 1024,
        collection_id=collection,
        query_fts="text",
        retrieval_mode=mode,
        allow_managed=True,
        property_filters={"external_ref_id": {"eq": "second"}, "knowledge_id": {"eq": "kb"}},
    )
    assert channels == ({"fts", "vector", "trigram"} if mode == "hybrid" else {mode})
    if removed:
        assert results == []
    else:
        [hit] = results
        assert hit["doc_props"] == {"source_file_name": "second.pdf", "external_ref_id": "second"}
        assert hit["source_location"] == {"page": 2}
