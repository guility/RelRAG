"""A signed maintenance call can only refresh a live member from identical bytes."""

import base64
import hashlib
import secrets
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import falcon.asgi
import pytest
from falcon.testing import TestClient as Client

from relrag.domain.exceptions import PermissionDenied
from relrag.infrastructure.auth.obo import ReindexTarget, issue_obo_assertion, verify_obo_assertion
from relrag.infrastructure.embedding.openai_provider import EmbeddingsUnavailable
from relrag.infrastructure.s3_ingestion.reindex import PostgresReindexStore
from relrag.infrastructure.s3_ingestion.worker import MAX_OBJECT_BYTES, WORKER_SUBJECT
from relrag.interfaces.api.middleware.auth import AuthMiddleware
from relrag.interfaces.api.resources.reindex_file import ReindexFileResource


@pytest.fixture
def api():
    secret = secrets.token_urlsafe(40)
    collection, knowledge, file = uuid4(), str(uuid4()), str(uuid4())
    logical_file, doc = uuid4(), uuid4()
    data = b"First paragraph\n\nSecond paragraph."
    digest = hashlib.sha256(data).digest()
    source = secrets.token_bytes(32)
    row = (
        logical_file,
        "example.txt",
        "version-1",
        digest,
        "ready",
        doc,
        source,
        "blobs/" + source.hex(),
        "text/plain",
    )
    conn = AsyncMock()
    conn.execute.return_value.fetchone.return_value = row

    @asynccontextmanager
    async def connection():
        yield conn

    loader, permissions = AsyncMock(), AsyncMock()
    loader.execute.return_value = SimpleNamespace(id=doc)
    permissions.resolve_search_scope.return_value = [collection]
    app = falcon.asgi.App(middleware=[AuthMiddleware(verify_obo_assertion, obo_secret=secret)])
    app.add_route(
        "/v1/external/files/{file_reference}/reindex",
        ReindexFileResource(PostgresReindexStore(SimpleNamespace(connection=connection), loader, WORKER_SUBJECT, MAX_OBJECT_BYTES), permissions),
    )
    target = ReindexTarget(collection_id=str(collection), knowledge_id=knowledge, file_id=file)

    def headers(actor="open-webui", issuer="relrag-obo/open-webui", scope=target):
        return {
            "Authorization": "Bearer relrag-obo-required",
            "X-RelRAG-OBO": issue_obo_assertion(
                principal_id="alice",
                actor=actor,
                issuer=issuer,
                secret=secret,
                reindex_target=scope,
            ),
        }

    url = f"/v1/external/files/{file}/reindex"
    body = {
        "collection_id": str(collection),
        "knowledge_id": knowledge,
        "content_base64": base64.b64encode(data).decode(),
    }
    client = Client(app)

    def submit(path=url, auth=None, **updates):
        return client.simulate_post(path, headers=auth or headers(), json={**body, **updates})

    return SimpleNamespace(**locals())


def test_verified_original_reparsed_for_existing_identity(api):
    for _ in range(2):
        response = api.submit()
        assert response.status_code == 200
        assert response.json == {
            "status": "ready",
            "document_id": str(api.doc),
            "file_id": api.file,
            "knowledge_id": api.knowledge,
        }
    api.permissions.resolve_search_scope.assert_awaited_with("alice", api.collection)
    sql, args = api.conn.execute.await_args.args
    assert api.file in args and api.knowledge in args and api.collection in args
    assert "OpenWebUI-Knowledge-Ids" in sql and "s3_external_file_tombstone" in sql
    for call in api.loader.execute.await_args_list:
        subject, document = call.args
        assert subject == WORKER_SUBJECT
        assert document.content == api.data.decode()
        assert document.source_segments and document.source_hash == api.source
        source = call.kwargs["source"]
        assert call.kwargs["reindex"] and source.file_id == api.logical_file
        assert source.knowledge_id == api.knowledge and source.document_id == api.doc
        assert source.digest == api.digest and source.version == "version-1"


def test_reject_ordinary_requests_or_substituted_target(api):
    assert api.submit(auth=api.headers(scope=None)).status_code == 403
    assert api.submit(auth=api.headers(actor="other")).status_code == 403
    assert api.submit(auth=api.headers(issuer="relrag-obo/other")).status_code == 403
    assert api.submit(knowledge_id=str(uuid4())).status_code == 403
    assert api.submit(collection_id=str(uuid4())).status_code == 403
    assert api.submit(path=api.url.replace(api.file, str(uuid4()))).status_code == 403
    api.permissions.resolve_search_scope.return_value = []
    assert api.submit().status_code == 403
    api.conn.execute.assert_not_called()
    api.loader.execute.assert_not_called()


def test_never_replace_a_missing_or_changed_original(api):
    assert api.submit(content_base64="!").status_code == 400
    assert api.submit(content_base64="YWJj").status_code == 409
    api.conn.execute.return_value.fetchone.return_value = (*api.row[:4], "pending", *api.row[5:])
    assert api.submit().status_code == 409
    api.conn.execute.return_value.fetchone.return_value = None
    assert api.submit().status_code == 404
    api.loader.execute.assert_not_called()


@pytest.mark.parametrize(
    ("exc", "status"),
    [(PermissionDenied("denied"), 403), (EmbeddingsUnavailable("offline"), 503)],
)
def test_index_failure_not_reported_as_success(api, exc, status):
    api.loader.execute.side_effect = exc
    assert api.submit().status_code == status
