"""Tests for HNSW candidate breadth and the 2048D halfvec rerank."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.application.use_cases.search.hybrid_search import HybridSearchInput, HybridSearchUseCase
from relrag.infrastructure.persistence.postgres.chunk_repository import PostgresChunkRepository


class FakeCursor:
    def __init__(self, rows=()) -> None:
        self._rows = list(rows)

    async def fetchall(self):
        return self._rows

    async def fetchone(self):
        return self._rows[0] if self._rows else None


class FakeConnection:
    def __init__(self, collection_id, vector_rows, dimensions=2048, *, lexical=False) -> None:
        self.dimensions = dimensions
        self.lexical = lexical
        self.collection_id = collection_id
        self.vector_rows = vector_rows
        self.calls: list[tuple[str, object]] = []

    async def execute(self, query, params=()):
        self.calls.append((query, params))
        if "SELECT col.id, col.text_search_config, cfg.embedding_dimensions" in query:
            return FakeCursor([(self.collection_id, "simple", self.dimensions)])
        if "set_config('hnsw.ef_search'" in query:
            return FakeCursor([(int(params[0]),)])
        if "AS small_scope" in query:
            return FakeCursor([(False,)])
        if self.lexical and "AS channel_score" in query:
            return FakeCursor(self.vector_rows)
        if "WITH vector_candidates AS MATERIALIZED" in query or "c.embedding::vector(1024)" in query:
            return FakeCursor(self.vector_rows)
        return FakeCursor()


@pytest.mark.parametrize("dimensions", [1024, 1536])
@pytest.mark.parametrize("requested,expected", [(10, 40), (100, 100), (1200, 1000)])
@pytest.mark.asyncio
async def test_vector_search_uses_at_least_the_candidate_breadth(dimensions, requested, expected):
    conn = FakeConnection(uuid4(), [], dimensions)
    await PostgresChunkRepository(conn).search(
        [0.1] * dimensions,
        collection_id=conn.collection_id,
        retrieval_mode="vector",
        candidate_limit=requested,
    )
    settings = [(sql, args) for sql, args in conn.calls if "set_config('hnsw.ef_search'" in sql]
    assert len(settings) == 1
    sql, args = settings[0]
    assert "current_setting" in sql and "true)" in sql
    assert args == (str(expected),)


@pytest.mark.asyncio
async def test_scoped_vector_keeps_ordered_stream_until_access_checked_limit():
    conn = FakeConnection(uuid4(), [], 1024)
    await PostgresChunkRepository(conn).search(
        [0.1] * 1024,
        collection_id=conn.collection_id,
        query_fts="NCT12345678",
        property_filters={"knowledge_id": {"eq": "kb"}},
    )
    [vector] = [q for q, _ in conn.calls if "WITH compatible" in q]
    assert all("SET LOCAL jit" not in q for q, _ in conn.calls)
    assert "WHERE id = c.pack_id LIMIT 1" in vector
    assert vector.rindex("s3_external_file_tombstone") < vector.rindex("ORDER BY")
    assert vector.rindex("ORDER BY") < vector.rindex("LIMIT %s")
    [fts] = [q for q, _ in conn.calls if "ts_rank_cd(" in q]
    assert "JOIN pack p ON p.id = c.pack_id" in fts


def _search_service(conn):
    permissions = AsyncMock()
    permissions.resolve_search_scope.return_value = [conn.collection_id]
    provider = AsyncMock()
    provider.embed.return_value = [[0.1] * 1024]
    configs = AsyncMock()
    configs.get_by_collection_id.return_value = SimpleNamespace(embedding_dimensions=1024)

    @asynccontextmanager
    async def factory():
        yield SimpleNamespace(chunks=PostgresChunkRepository(conn), configurations=configs)

    return HybridSearchUseCase(factory, permissions, provider)


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
@pytest.mark.parametrize("ef_search", [None, 40, 100, 250, 500, 1000])
@pytest.mark.asyncio
async def test_explicit_breadth_applies_only_to_one_search(mode, ef_search):
    collection = uuid4()
    location = {"type": "pdf_page", "page": 2}
    conn = FakeConnection(
        collection, [(uuid4(), uuid4(), uuid4(), "result", 0.9, {"title": "doc"}, location)], 1024
    )
    search = _search_service(conn)
    for requested in (ef_search, None):
        conn.calls.clear()
        hits = await search.execute(
            "alice", HybridSearchInput(collection, "query", retrieval_mode=mode, ef_search=requested)
        )
        [(sql, args)] = [c for c in conn.calls if "set_config('hnsw.ef_search'" in c[0]]
        assert "true)" in sql and args == (str(requested or 100),)
        assert ("current_setting" in sql) == (requested is None)
        assert hits[0].metadata == ({"ef_search": requested} if requested is not None else {})
        assert hits[0].document_title == "doc" and hits[0].location == location


@pytest.mark.parametrize("mode", ["vector", "hybrid", "fts", "trigram"])
@pytest.mark.parametrize("ef_search", [None, 500])
@pytest.mark.asyncio
async def test_trace_is_local_to_query_and_only_first_hit(mode, ef_search):
    collection = uuid4()
    rows = [(uuid4(), uuid4(), uuid4(), "private text", s, {}, None) for s in [0.8, 0.3]]
    search = _search_service(FakeConnection(collection, rows, 1024, lexical=True))
    traced, normal = await asyncio.gather(
        search.execute(
            "alice",
            HybridSearchInput(collection, "query", retrieval_mode=mode, ef_search=ef_search, trace_search=True),
        ),
        search.execute("bob", HybridSearchInput(collection, "query", retrieval_mode=mode)),
    )
    assert len(traced) == len(normal) == 2
    assert all(hit.metadata == {} for hit in normal)
    assert "relrag_trace_ms" not in traced[1].metadata
    assert traced[0].metadata.get("ef_search") == ((ef_search or 100) if mode in {"vector", "hybrid"} else None)
    trace = json.loads(traced[0].metadata["relrag_trace_ms"])
    assert set(trace) == {"scope", "config", "embedding", "vector", "fts", "trigram", "fusion", "metadata", "other", "total"}
    assert all(isinstance(t, (float, int)) and t >= 0 for t in trace.values())
    assert trace.pop("total") == pytest.approx(sum(trace.values()), abs=0.001)
    assert trace["scope"] > 0 and trace["config"] > 0
    for channel in ("vector", "fts", "trigram"):
        assert (trace[channel] > 0) == (mode in {"hybrid", channel})
    assert (trace["embedding"] > 0) == (mode in {"hybrid", "vector"})


@pytest.mark.parametrize("confirmation", [None, (100,)])
@pytest.mark.asyncio
async def test_explicit_breadth_requires_database_confirmation(monkeypatch, confirmation):
    monkeypatch.setattr(FakeCursor, "fetchone", AsyncMock(return_value=confirmation))
    conn = FakeConnection(uuid4(), [], 1024)
    with pytest.raises(RuntimeError, match="ef_search"):
        await PostgresChunkRepository(conn).search(
            [0.1] * 1024, collection_id=conn.collection_id, ef_search=250
        )
    assert not any("AS channel_score" in sql for sql, _ in conn.calls)


@pytest.mark.parametrize("mode", ["fts", "trigram"])
@pytest.mark.asyncio
async def test_lexical_mode_never_sets_hnsw_breadth(mode):
    conn = FakeConnection(uuid4(), [], 1024)
    await PostgresChunkRepository(conn).search(
        [], collection_id=conn.collection_id, query_fts="query", retrieval_mode=mode, ef_search=500
    )
    assert not any("hnsw." in sql for sql, _ in conn.calls)


@pytest.mark.asyncio
async def test_coincident_scores_keep_channel_ranks_after_reindex() -> None:
    collection, pack, document = uuid4(), uuid4(), uuid4()
    ids = sorted(uuid4() for _ in range(3))
    rows = [(i, pack, document, "synthetic", 1.0, {}, None) for i in ids]
    for candidates in (rows[::-1], rows[1:] + rows[:1]):
        conn = FakeConnection(collection, candidates)
        hits = await PostgresChunkRepository(conn).search(
            [0.1] * 2048, collection_id=collection, retrieval_mode="hybrid", query_fts="trial4"
        )
        assert [row["chunk_id"] for row in hits] == ids
        assert [row["_channel_ranks"]["vector"] for row in hits] == [1, 2, 3]


@pytest.mark.asyncio
async def test_2048d_search_uses_halfvec_for_candidates_and_float32_for_rerank() -> None:
    collection_id = uuid4()
    chunk_id, pack_id, document_id = uuid4(), uuid4(), uuid4()
    location = {"version": 1, "type": "pdf_page", "page": 4}
    conn = FakeConnection(
        collection_id,
        [(chunk_id, pack_id, document_id, "synthetic", 0.9, {}, location)],
    )

    results = await PostgresChunkRepository(conn).search(
        [0.1] * 2048,
        collection_ids=[collection_id],
        retrieval_mode="vector",
        limit=5,
        candidate_limit=10,
    )

    search_call = next(query for query, _ in conn.calls if "WITH vector_candidates" in query)
    assert "ORDER BY c.embedding::halfvec(2048)" in search_call
    assert "ORDER BY embedding::vector(2048)" in search_call
    assert any(
        "SET LOCAL hnsw.iterative_scan = 'strict_order'" in query
        for query, _ in conn.calls
    )
    assert any(
        "set_config('hnsw.ef_search'" in query and params == ("40",)
        for query, params in conn.calls
    )
    assert results[0]["chunk_id"] == chunk_id
    assert results[0]["vector_score"] == 0.9
    assert results[0]["source_location"] == location


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("candidate_limit", "expected_ann_limit", "expected_ef_search"),
    [(10, 40, "40"), (400, 1000, "1000"), (1000, 1000, "1000")],
)
async def test_2048d_search_caps_hnsw_settings_to_supported_range(
    candidate_limit: int,
    expected_ann_limit: int,
    expected_ef_search: str,
) -> None:
    collection_id = uuid4()
    conn = FakeConnection(collection_id, [])

    await PostgresChunkRepository(conn).search(
        [0.1] * 2048,
        collection_ids=[collection_id],
        retrieval_mode="vector",
        limit=10,
        candidate_limit=candidate_limit,
    )

    ef_search_call = next(
        params
        for query, params in conn.calls
        if "set_config('hnsw.ef_search'" in query
    )
    search_params = next(
        params for query, params in conn.calls if "WITH vector_candidates" in query
    )
    assert ef_search_call == (expected_ef_search,)
    assert search_params[-4] == expected_ann_limit


@pytest.mark.asyncio
@pytest.mark.parametrize("dimensions", [1024, 2048])
@pytest.mark.parametrize("mode", ["word_similarity", "similarity"])
async def test_small_kb_ranks_only_authorized_chunks_before_metadata(dimensions, mode):
    class SmallScope(FakeConnection):
        async def execute(self, query, params=()):
            cursor = await super().execute(query, params)
            if "AS small_scope" in query:
                assert "OpenWebUI-Knowledge-Ids" in query
                assert "s3_external_file_tombstone" in query
                return FakeCursor([(True,)])
            return cursor

    db = SmallScope(uuid4(), [], dimensions)
    await PostgresChunkRepository(db).search(
        [0.01] * dimensions, collection_id=db.collection_id,
        query_fts="documentation validation requirements", property_filters={"knowledge_id": "kb"},
        allow_managed=True, trigram_mode=mode,
    )
    exact = [(q, args) for q, args in db.calls if "eligible_packs AS MATERIALIZED" in q]
    assert len(exact) == 2
    statements = [q for q, _ in db.calls]
    assert statements.index("SET LOCAL jit = off") < statements.index(exact[0][0])
    for statement, args in exact:
        assert statement.index("s3_external_file_tombstone") < statement.index("CROSS JOIN LATERAL")
        assert statement.index("CROSS JOIN LATERAL") < statement.index("LIMIT %s") < statement.index("json_object_agg")
        assert ["kb"] in args and "pack_id = eligible.id" in statement
    assert "guard.ok" in exact[0][0] and "channel_score DESC" in exact[0][0]
    assert "halfvec" not in exact[0][0]
    expected = "word_similarity(%s, c.content)" if mode == "word_similarity" else "similarity(c.content, %s)"
    assert expected in exact[1][0]
    assert any("ts_rank_cd" in q and "eligible_packs" not in q for q, _ in db.calls)
