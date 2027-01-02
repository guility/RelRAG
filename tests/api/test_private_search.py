"""The gateway must not cache delegated data or silently narrow a query."""

from unittest.mock import AsyncMock
from uuid import uuid4

import falcon.asgi
import pytest
from falcon.testing import TestClient
from tests.api.conftest import AuthBypassMiddleware

from relrag.interfaces.api.middleware.passthrough import PassthroughResponse
from relrag.interfaces.api.resources.search import SearchResource
from relrag.interfaces.api.resources.vector_store_search import VectorStoreSearchResource


@pytest.fixture
def client():
    service = AsyncMock()
    service.execute.return_value = []
    app = falcon.asgi.App[falcon.asgi.Request, falcon.asgi.Response]()
    app.add_middleware(PassthroughResponse())
    app.add_middleware(AuthBypassMiddleware())
    app.add_route("/v1/vector_stores/{vector_store_id}/search", VectorStoreSearchResource(service))
    app.add_route("/v1/collections/{collection_id}/search", SearchResource(service))
    return TestClient(app)


@pytest.mark.parametrize("route", ["vector_stores", "collections"])
@pytest.mark.parametrize("query,status", [("hello", 200), (["hello", "another"], 400), ("", 400)])
def test_private_even_on_error(client, route, query, status):
    result = client.simulate_post(f"/v1/{route}/{uuid4()}/search", json={"query": query})
    assert result.status_code == status
    assert result.headers["cache-control"] == "private, no-store"


@pytest.mark.parametrize(
    "options",
    [
        {"rewrite_query": True},
        {"rewrite_query": 0},
        {"vector_weight": 1},
        {"candidate_limit": 3},
        {"fusion": "rrf"},
        {"ranking_options": {"ignored": True}},
    ],
)
def test_unsupported_vector_options_are_not_ignored(client, options):
    body = {"query": "x", **options}
    assert client.simulate_post(f"/v1/vector_stores/{uuid4()}/search", json=body).status_code == 400


@pytest.mark.parametrize("invalid", [None, True, "0.5", -1, float("inf")])
def test_invalid_weight(client, invalid):
    body = {"query": "x", "fts_weight": invalid}
    assert client.simulate_post(f"/v1/collections/{uuid4()}/search", json=body).status_code == 400
