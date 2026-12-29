"""Verify the delegated user reaching native RelRAG resources through LiteLLM."""

import secrets
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4

import falcon.asgi
import pytest
from falcon.testing import TestClient

from relrag.domain.value_objects import PermissionAction
from relrag.infrastructure.auth.obo import issue_obo_assertion, verify_obo_assertion
from relrag.infrastructure.persistence.postgres.s3_files import PostgresFileCatalog
from relrag.interfaces.api.middleware.auth import AuthMiddleware
from relrag.interfaces.api.resources.s3_files import S3FileResource
from relrag.interfaces.api.resources.search import SearchResource

MARKER = "Bearer relrag-obo-required"
INDEX = uuid4()
SEARCH = f"/v1/collections/{INDEX}/search"
FILE = f"/v1/external/files/sample/content?collection_id={INDEX}"


@pytest.fixture
def api():
    secret = secrets.token_urlsafe(32)
    issuer = "relrag-obo/open-webui"
    keycloak = Mock()
    keycloak.decode_token.return_value = SimpleNamespace(user_id="local", email=None, username=None)
    auth = AuthMiddleware(verify_obo_assertion, keycloak, obo_secret=secret, obo_issuers={issuer})
    app = falcon.asgi.App(middleware=[auth])
    search = AsyncMock()
    search.execute.return_value = []
    permissions = AsyncMock()
    permissions.resolve_search_scope.return_value = []
    app.add_route("/v1/collections/{collection_id}/search", SearchResource(search))
    app.add_route(
        "/v1/external/files/{file_reference}/content",
        S3FileResource(PostgresFileCatalog(Mock()), permissions),
        suffix="content",
    )
    token = issue_obo_assertion(principal_id="reader", actor="ui", issuer=issuer, secret=secret)
    return TestClient(app), token, search, permissions, keycloak


def test_passthrough_uses_delegated_subject_and_preserves_file_acl(api):
    client, token, search, permissions, keycloak = api
    headers = {"Authorization": MARKER, "X-RelRAG-OBO": token}
    assert client.simulate_post(SEARCH, headers=headers, json={"query": "trial"}).status_code == 200
    assert search.execute.await_args.args[0] == "reader"
    assert client.simulate_get(FILE, headers=headers).status_code == 403
    permissions.resolve_search_scope.assert_awaited_once_with("reader", INDEX)
    keycloak.decode_token.assert_not_called()


def test_passthrough_rejects_missing_invalid_or_ambiguous_identity(api):
    client, token, _, permissions, keycloak = api
    for headers in (
        {"Authorization": MARKER},
        {"Authorization": MARKER, "X-RelRAG-OBO": "invalid"},
        {"Authorization": MARKER, "X-RelRAG-OBO": "Bearer " + token},
        {"Authorization": MARKER, "X-RelRAG-OBO": token + "," + token},
        {"X-RelRAG-OBO": token},
        {"Authorization": "Bearer local", "X-RelRAG-OBO": token},
    ):
        response = client.simulate_get(FILE, headers=headers)
        assert response.status_code == 401
        assert token not in response.text
    keycloak.decode_token.assert_not_called()
    permissions.resolve_search_scope.assert_not_awaited()


@pytest.mark.parametrize("secret_configured", [True, False])
def test_passthrough_rejects_untrusted_issuer_or_missing_verifier(secret_configured):
    secret = secrets.token_urlsafe(32)
    token = issue_obo_assertion(
        principal_id="reader", actor="ui", issuer="relrag-obo/test", secret=secret
    )
    auth = AuthMiddleware(verify_obo_assertion,
        obo_secret=secret if secret_configured else "",
        obo_issuers={"relrag-obo/open-webui"} if secret_configured else {"relrag-obo/test"},
    )
    app = falcon.asgi.App(middleware=[auth])
    search = AsyncMock()
    app.add_route("/v1/collections/{collection_id}/search", SearchResource(search))
    headers = {"Authorization": MARKER, "X-RelRAG-OBO": token}
    result = TestClient(app).simulate_post(SEARCH, headers=headers, json={"query": "trial"})
    assert result.status_code == 401
    search.execute.assert_not_awaited()


def test_direct_search_keeps_existing_identity_sources(api):
    client, token, search, _, keycloak = api
    for headers, expected in (
        ({}, "anonymous"),
        ({"Authorization": "Bearer " + token}, "reader"),
        ({"Authorization": "Bearer local"}, "local"),
    ):
        result = client.simulate_post(SEARCH, headers=headers, json={"query": "trial"})
        assert result.status_code == 200
        assert search.execute.await_args.args[0] == expected
    keycloak.decode_token.assert_called_once_with("local")


@pytest.mark.parametrize(
    ("actor", "issuer", "via_gateway", "expected_status"),
    [
        ("open-webui", "relrag-obo/open-webui", True, 200),
        ("other", "relrag-obo/open-webui", True, 403),
        ("open-webui", "relrag-obo/litellm", True, 403),
        ("other", "relrag-obo/litellm", False, 200),
    ],
)
def test_gateway_membership_sync_requires_signed_openwebui_identity(
    actor, issuer, via_gateway, expected_status
):
    secret = secrets.token_urlsafe(32)
    auth = AuthMiddleware(verify_obo_assertion,
        obo_secret=secret, obo_issuers={"relrag-obo/open-webui", "relrag-obo/litellm"}
    )
    token = issue_obo_assertion(principal_id="reader", actor=actor, issuer=issuer, secret=secret)
    headers = (
        {"Authorization": MARKER, "X-RelRAG-OBO": token}
        if via_gateway
        else {"Authorization": "Bearer " + token}
    )
    app = falcon.asgi.App(middleware=[auth])
    permissions = AsyncMock()
    permissions.resolve_search_scope.return_value = [INDEX]
    pool = MagicMock()
    conn = MagicMock(
        execute=AsyncMock(return_value=SimpleNamespace(fetchall=AsyncMock(return_value=[])))
    )
    pool.connection.return_value.__aenter__.return_value = conn
    app.add_route(
        "/v1/collections/{collection_id}/external/knowledge-memberships",
        S3FileResource(PostgresFileCatalog(pool), permissions),
        suffix="knowledge_memberships",
    )
    result = TestClient(app).simulate_put(
        f"/v1/collections/{INDEX}/external/knowledge-memberships",
        headers=headers,
        json={"knowledge_id": "example", "external_ref_ids": []},
    )
    assert result.status_code == expected_status
    if expected_status == 403:
        pool.connection.assert_not_called()
    else:
        permissions.resolve_search_scope.assert_awaited_once_with("reader", INDEX)
        conn.execute.assert_awaited_once()


@pytest.mark.parametrize(
    ("actor", "issuer", "mode", "collection", "can_write", "status"),
    [
        ("open-webui", "relrag-obo/open-webui", "soft", INDEX, True, 200),
        ("open-webui", "relrag-obo/open-webui", "soft", INDEX, False, 403),
        ("other", "relrag-obo/open-webui", "soft", INDEX, True, 403),
        ("open-webui", "relrag-obo/litellm", "soft", INDEX, True, 403),
        ("open-webui", "relrag-obo/open-webui", "hard", INDEX, True, 403),
        ("open-webui", "relrag-obo/open-webui", "soft", None, True, 400),
        ("open-webui", "relrag-obo/open-webui", "soft", uuid4(), True, 404),
    ],
)
def test_gateway_delete_only_allows_scoped_openwebui_soft_delete(
    actor, issuer, mode, collection, can_write, status
):
    secret = secrets.token_urlsafe(32)
    auth = AuthMiddleware(verify_obo_assertion,
        obo_secret=secret, obo_issuers={"relrag-obo/open-webui", "relrag-obo/litellm"}
    )
    token = issue_obo_assertion(principal_id="reader", actor=actor, issuer=issuer, secret=secret)
    app = falcon.asgi.App(middleware=[auth])
    permissions = AsyncMock()
    permissions.check.return_value = can_write
    row = (uuid4(), INDEX, None, None, "public", "ready", None, None, None, False, "sample")
    cursor = AsyncMock()
    # Initial lookup, absence of a protected grace period, then soft deletion.
    cursor.fetchone.side_effect = [row, None, None]
    pool = MagicMock()
    conn = MagicMock(execute=AsyncMock(return_value=cursor))
    pool.connection.return_value.__aenter__.return_value = conn
    app.add_route("/v1/external/files/{file_reference}", S3FileResource(PostgresFileCatalog(pool), permissions))
    params = {"mode": mode}
    if collection:
        params["collection_id"] = str(collection)
    result = TestClient(app).simulate_delete(
        "/v1/external/files/sample",
        headers={"Authorization": MARKER, "X-RelRAG-OBO": token},
        params=params,
    )
    assert result.status_code == status
    if status == 200 or not can_write:
        permissions.check.assert_awaited_once_with("reader", INDEX, PermissionAction.WRITE)
    else:
        permissions.check.assert_not_awaited()
    if status == 200:
        assert result.json["mode"] == "soft"
        assert "UPDATE logical_file SET state = 'soft_deleted'" in conn.execute.await_args.args[0]
    else:
        conn.transaction.assert_not_called()
        if status == 400 or (status == 403 and can_write):
            pool.connection.assert_not_called()
