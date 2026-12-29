"""The admin adapter may configure one knowledge base, never the shared collection."""

import secrets
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import falcon.asgi
import pytest
from falcon.testing import TestClient as Client

from relrag.infrastructure.auth.obo import ChunkingTarget, issue_obo_assertion, verify_obo_assertion
from relrag.infrastructure.persistence.postgres.chunk_settings import PostgresProfileStore
from relrag.interfaces.api.middleware.auth import AuthMiddleware
from relrag.interfaces.api.resources.chunk_settings import ChunkSettingsResource


@pytest.fixture
def app():
    secret = secrets.token_urlsafe(40)
    collection, kb = uuid4(), str(uuid4())
    conn, permissions = AsyncMock(), AsyncMock()
    permissions.resolve_search_scope.return_value = [collection]
    conn.execute.return_value.fetchone.return_value = (2, 1000)

    @asynccontextmanager
    async def connect():
        yield conn

    site = falcon.asgi.App(middleware=[AuthMiddleware(verify_obo_assertion, obo_secret=secret, require_passthrough=True)])
    site.add_route(
        "/v1/external/files/chunking/{knowledge_id}",
        ChunkSettingsResource(PostgresProfileStore(SimpleNamespace(connection=connect)), permissions),
    )

    def post(body, *, scope=kb, path=kb):
        assertion = issue_obo_assertion(
            principal_id="alice",
            actor="open-webui",
            issuer="relrag-obo/open-webui",
            secret=secret,
            chunking_target=ChunkingTarget(str(collection), scope) if scope else None,
        )
        return Client(site).simulate_post(
            f"/v1/external/files/chunking/{path}",
            json=body,
            headers={"Authorization": "Bearer relrag-obo-required", "X-RelRAG-OBO": assertion},
        )

    return SimpleNamespace(
        post=post, conn=conn, permissions=permissions, kb=kb, collection=collection
    )


CONFIG = {"mode": "headings", "heading_depth": 2, "max_tokens": 1000}


def test_roundtrip(app):
    app.conn.execute.return_value.fetchall.return_value = [("md", CONFIG)]
    result = app.post({"file_type": "md", "profile": CONFIG})
    assert result.status_code == 200
    assert result.json["profiles"] == {"md": CONFIG}
    assert result.json["encoding"] == "cl100k_base"
    assert result.json["collection_id"] == str(app.collection)
    assert result.json["knowledge_id"] == app.kb
    assert app.conn.execute.await_args_list[1].args[1][:3] == (app.collection, app.kb, "md")
    assert app.post({}).json == result.json
    app.conn.execute.return_value.fetchall.return_value = []
    assert app.post({"file_type": "md", "profile": {"mode": "collection"}}).json["profiles"] == {}


def test_requires_admin_scope_exact_target_and_collection_access(app):
    assert app.post({}, scope=None).status_code == 403
    assert app.post({}, path=str(uuid4())).status_code == 403
    app.permissions.resolve_search_scope.return_value = []
    assert app.post({}).status_code == 403
    app.conn.execute.assert_not_awaited()


@pytest.mark.parametrize(
    "profile",
    [
        {**CONFIG, "max_tokens": 1001},
        {**CONFIG, "heading_depth": 7},
        {**CONFIG, "heading_depth": True},
        {**CONFIG, "max_tokens": "1000"},
        {**CONFIG, "mode": "collection"},
        {},
        None,
    ],
)
def test_invalid_profile_never_written(app, profile):
    assert app.post({"file_type": "md", "profile": profile}).status_code == 400
    app.conn.execute.assert_not_awaited()
