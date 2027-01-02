"""Only a resource-bound Open WebUI grant can expose managed data."""

import secrets
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import falcon.asgi
import pytest
from falcon.testing import TestClient

from relrag.infrastructure.auth.obo import issue_obo_assertion, verify_obo_assertion
from relrag.infrastructure.persistence.postgres.s3_files import PostgresFileCatalog
from relrag.interfaces.api.middleware.auth import AuthMiddleware
from relrag.interfaces.api.resources.s3_files import S3FileResource
from relrag.interfaces.api.resources.search import SearchResource
from relrag.interfaces.api.resources.vector_store_search import VectorStoreSearchResource

INDEX = str(uuid4())
SECRET = secrets.token_urlsafe(32)
NATIVE = f"/v1/collections/{INDEX}/search"
VECTOR = f"/v1/vector_stores/{INDEX}/search"
FILE = f"/v1/external/files/report/content?collection_id={INDEX}"


def headers(target=None, actor="open-webui"):
    options = {} if target is None else {"read_target": target}
    token = issue_obo_assertion(
        principal_id="viewer", actor=actor, issuer="relrag-obo/open-webui", secret=SECRET, **options
    )
    return {"Authorization": "Bearer relrag-obo-required", "X-RelRAG-OBO": token}


@pytest.fixture
def api():
    auth = AuthMiddleware(verify_obo_assertion, obo_secret=SECRET, require_passthrough=True)
    app = falcon.asgi.App(middleware=[auth])
    search = AsyncMock()
    search.execute.return_value = []
    app.add_route("/v1/collections/{collection_id}/search", SearchResource(search))
    app.add_route("/v1/vector_stores/{vector_store_id}/search", VectorStoreSearchResource(search))
    checker = AsyncMock()
    checker.resolve_search_scope.return_value = []
    app.add_route(
        "/v1/external/files/{file_reference}/content",
        S3FileResource(PostgresFileCatalog(Mock()), checker),
        suffix="content",
    )
    return TestClient(app), search.execute, checker


@pytest.mark.parametrize("path", [NATIVE, VECTOR])
def test_unsigned_filters_never_authorize_managed_content(api, path):
    client, execute, _ = api
    for filters in ({}, {"knowledge_id": "kb"}, {"external_ref_id": "report"}):
        response = client.simulate_post(path, headers=headers(), json={
            "query": "text", "filters": filters, "allow_managed": True,
        })
        assert response.status_code == 200
        assert execute.await_args.args[1].allow_managed is False


@pytest.mark.parametrize("path", [NATIVE, VECTOR])
def test_signed_search_requires_exact_collection_kb_and_optional_file(api, path):
    from relrag.infrastructure.auth.obo import ReadTarget

    client, execute, _ = api
    target = ReadTarget(INDEX, "kb", "report")
    valid = {"knowledge_id": {"eq": "kb"}, "external_ref_id": {"eq": "report"}}
    for filters in ({}, {"knowledge_id": "kb"}, {**valid, "knowledge_id": "other"},
                    {**valid, "knowledge_id": {"one_of": ["kb", "other"]}},
                    {**valid, "external_ref_id": "other"}):
        response = client.simulate_post(path, headers=headers(target), json={
            "query": "q", "filters": filters,
        })
        assert response.status_code == 403
        assert response.json["error"]["code"] == "PERMISSION_DENIED"
    body = {"query": "q", "filters": valid}
    for auth in (headers(ReadTarget(str(uuid4()), "kb", "report")), headers(target, "other")):
        assert client.simulate_post(path, headers=auth, json=body).status_code in (401, 403)
    execute.assert_not_awaited()
    assert client.simulate_post(path, headers=headers(target), json=body).status_code == 200
    assert execute.await_args.args[1].allow_managed is True


def test_file_read_is_bound_to_operation_and_reference(api):
    from relrag.infrastructure.auth.obo import ReadTarget

    client, execute, permissions = api
    auth = headers(ReadTarget(INDEX, None, "report"))
    for path in (FILE.replace("report", "other"), FILE.replace(INDEX, str(uuid4()))):
        response = client.simulate_get(path, headers=auth)
        assert response.status_code == 403
        assert response.json["error"]["code"] == "PERMISSION_DENIED"
    assert client.simulate_get(FILE, headers=headers(ReadTarget(INDEX, "kb"))).status_code == 403
    assert client.simulate_post(NATIVE, headers=auth, json={"query": "q"}).status_code == 403
    permissions.resolve_search_scope.assert_not_awaited()
    execute.assert_not_awaited()
    assert client.simulate_get(FILE, headers=auth).status_code == 403
    permissions.resolve_search_scope.assert_awaited_once()
