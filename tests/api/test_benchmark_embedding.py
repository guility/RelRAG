"""Exercise preparation and replay through both authenticated search APIs."""

import json
import secrets
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import falcon.asgi
import pytest
from falcon.testing import TestClient

from relrag.application.use_cases.search.hybrid_search import HybridSearchUseCase
from relrag.infrastructure.auth.obo import issue_obo_assertion, verify_obo_assertion
from relrag.interfaces.api.middleware.auth import AuthMiddleware
from relrag.interfaces.api.resources.search import SearchResource
from relrag.interfaces.api.resources.vector_store_search import VectorStoreSearchResource

INDEX = UUID(int=1)
ISSUER = "relrag-obo/open-webui"


@pytest.fixture
def probe():
    secret = secrets.token_urlsafe(32)
    config = SimpleNamespace(id=uuid4(), embedding_model="model", embedding_dimensions=1024)
    permissions = AsyncMock()
    permissions.resolve_search_scope.return_value = [INDEX]
    provider = AsyncMock()
    provider.embed.return_value = [[0.123456789] * 1024]
    chunks = AsyncMock()
    chunks.search.return_value = [
        {
            "chunk_id": uuid4(),
            "document_id": uuid4(),
            "pack_id": uuid4(),
            "content": "text",
            "score": 0.5,
            "vector_score": 0.5,
            "fts_score": 0,
            "trigram_score": 0,
        }
        for _ in range(2)
    ]
    configs = AsyncMock()
    configs.get_by_collection_id.return_value = config

    @asynccontextmanager
    async def factory():
        yield SimpleNamespace(configurations=configs, chunks=chunks)

    def worker(prefix="Query: ", space="space"):
        app = falcon.asgi.App(middleware=[AuthMiddleware(verify_obo_assertion, obo_secret=secret, obo_issuers={ISSUER})])
        service = HybridSearchUseCase(
            factory,
            permissions,
            provider,
            query_prefix=prefix,
            benchmark_secret=secret,
            embedding_space=space,
        )
        app.add_route("/native/{collection_id}", SearchResource(service))
        app.add_route("/vector/{vector_store_id}", VectorStoreSearchResource(service))
        return TestClient(app)

    def search(
        token="prepare",
        *,
        user="alice",
        path="native",
        kb="kb",
        index=INDEX,
        query="test",
        prefix="Query: ",
        space="space",
        **options,
    ):
        headers = {}
        if user:
            assertion = issue_obo_assertion(
                principal_id=user,
                actor="webui",
                issuer=ISSUER,
                secret=secret,
            )
            headers["Authorization"] = f"Bearer {assertion}"
        body = {"query": query, "filters": {"knowledge_id": kb} if kb else {}}
        fields = {"trace_search": True, **options}
        if token is not None:
            fields["benchmark_embedding"] = token
        body.update(fields if path == "native" else {"ranking_options": {"relrag": fields}})
        return worker(prefix, space).simulate_post(f"/{path}/{index}", headers=headers, json=body)

    return SimpleNamespace(
        search=search,
        provider=provider,
        permissions=permissions,
        config=config,
        configs=configs,
        chunks=chunks,
    )


@pytest.mark.parametrize("dimensions", [1024, 1536, 2048])
@pytest.mark.parametrize("mode", ["hybrid", "vector"])
def test_replay_across_workers_preserves_embedding_and_search_guards(probe, dimensions, mode):
    probe.config.embedding_dimensions = dimensions
    probe.provider.embed.return_value = [[0.123456789] * dimensions]
    first = probe.search(retrieval_mode=mode).json["results"]
    token = first[0]["metadata"]["relrag_benchmark_embedding"]
    assert 0 < len(token) <= 32768
    assert "relrag_benchmark_embedding" not in first[1]["metadata"]
    assert "relrag_embedding_reused" not in first[0]["metadata"]
    replay = probe.search(token, path="vector", retrieval_mode=mode)
    hits = replay.json["data"]
    attrs = hits[0]["attributes"]
    assert attrs["relrag_embedding_reused"] == 1 and token not in replay.text
    assert "relrag_embedding_reused" not in hits[1]["attributes"]
    assert json.loads(attrs["relrag_trace_ms"])["embedding"] == 0
    assert (
        probe.chunks.search.await_count == probe.permissions.resolve_search_scope.await_count == 2
    )
    assert probe.configs.get_by_collection_id.await_count == 2
    for call in probe.chunks.search.await_args_list:
        assert call.kwargs["query_embedding"] == [0.123456789] * dimensions
    probe.provider.embed.assert_awaited_once_with(["Query: test"])
    probe.permissions.resolve_search_scope.return_value = []
    assert probe.search(token).status_code == 403
    assert probe.chunks.search.await_count == 2


@pytest.mark.parametrize("path", ["native", "vector"])
def test_probe_requires_delegation_trace_and_one_kb(probe, path):
    assert probe.search(user=None, path=path).status_code == 403
    for changes in (
        {"trace_search": False},
        {"kb": None},
        {"kb": {"one_of": ["a", "b"]}},
        {"retrieval_mode": "fts"},
        {"token": [0.3]},
        {"token": "x" * 32769},
    ):
        assert probe.search(path=path, **changes).status_code == 400
    probe.provider.embed.assert_not_awaited()
    probe.chunks.search.assert_not_awaited()


def test_reject_wrong_context_expired_or_invalid_token_without_reembedding(probe, monkeypatch):
    token = probe.search(path="vector").json["data"][0]["attributes"]["relrag_benchmark_embedding"]
    for changes in (
        {"user": "bob"},
        {"kb": "other"},
        {"index": uuid4()},
        {"query": "other"},
        {"prefix": "changed"},
        {"space": "other"},
        {"use_query_instruction": False},
    ):
        assert probe.search(token, **changes).status_code == 400
    assert probe.search("not-a-vector").status_code == 400
    altered = token[:50] + ("A" if token[50] != "A" else "B") + token[51:]
    assert probe.search(altered, path="vector").status_code == 400
    for field, changed in [
        ("id", uuid4()),
        ("embedding_model", "another"),
        ("embedding_dimensions", 2048),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(probe.config, field, changed)
            assert probe.search(token).status_code == 400
    later = time.time() + 121
    monkeypatch.setattr(time, "time", lambda: later)
    assert probe.search(token).status_code == 400
    probe.provider.embed.assert_awaited_once()
    probe.chunks.search.assert_awaited_once()


def test_no_leak_to_full_mode_or_empty_results(probe):
    probe.search()
    full = probe.search(None)
    assert (
        "relrag_benchmark_embedding" not in full.text and "relrag_embedding_reused" not in full.text
    )
    probe.chunks.search.return_value = []
    assert probe.search().json["results"] == []
    assert probe.provider.embed.await_count == 3
