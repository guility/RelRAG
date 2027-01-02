"""Exercise API policy through the real catalog adapter with controlled database rows."""

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import falcon.asgi
import pytest
from falcon.testing import TestClient

from relrag.application.dto.identity import RemovalTarget
from relrag.infrastructure.persistence.postgres.s3_files import PostgresFileCatalog
from relrag.interfaces.api.middleware.auth import RequestUser
from relrag.interfaces.api.resources.s3_files import S3FileResource


@pytest.fixture
def catalog():
    collection = uuid4()
    state = SimpleNamespace(
        actor=RequestUser("author"),
        collection=collection,
        sql=[],
        row=None,
        deleted=None,
        retained=None,
        expiry=None,
        allowed=True,
        domain=None,
        members=[],
        metadata=None,
        created=None,
    )

    async def execute(query, args):
        sql = " ".join(query.split())
        state.sql.append((sql, args))
        row = None
        if "SELECT id, collection_id" in sql or "SELECT id, external_ref_id, state" in sql:
            row = state.row
        elif "SELECT state, collection_id FROM s3_external_file_tombstone" in sql:
            row = state.deleted
        elif "SELECT classification" in sql:
            row = state.domain
        elif "SELECT e.state FROM s3_event_inbox" in sql:
            row = ("processing",)
        elif "SELECT metadata FROM logical_file" in sql:
            row = state.metadata
        elif "SELECT expires_at FROM knowledge_file_trash" in sql:
            row = state.expiry
        elif "FROM knowledge_file_trash" in sql:
            row = state.retained
        elif "SELECT knowledge_trash_days" in sql:
            row = None
        elif "FROM logical_file" in sql and state.preview:
            row = (b"PDF", "ready", None, True, True)
        return SimpleNamespace(
            fetchone=AsyncMock(return_value=row), fetchall=AsyncMock(return_value=state.members)
        )

    state.preview = False

    @asynccontextmanager
    async def connection():
        yield SimpleNamespace(execute=execute)

    class Actor:
        async def process_request(self, req, resp):
            req.context.user = state.actor

    async def check(*args):
        return state.allowed

    permissions = SimpleNamespace(
        check=check, resolve_search_scope=AsyncMock(return_value=[collection])
    )
    app = falcon.asgi.App(middleware=[Actor()])
    resource = S3FileResource(
        PostgresFileCatalog(SimpleNamespace(connection=connection)), permissions
    )
    app.add_route("/files/{file_reference}", resource)
    app.add_route("/files/{file_reference}/content", resource, suffix="content")
    app.add_route("/files/{file_reference}/restore", resource, suffix="restore")
    app.add_route("/catalog/{collection_id}", resource, suffix="catalog")
    app.add_route("/links/{collection_id}", resource, suffix="knowledge_memberships")
    app.add_route("/retention/{collection_id}", resource, suffix="retention")
    state.api = TestClient(app)
    state.params = {"collection_id": str(collection)}
    return state


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/catalog/c"),
        ("GET", "/retention/c"),
        ("PUT", "/files/f"),
        ("GET", "/files/f/content"),
        ("DELETE", "/files/f"),
    ],
)
def test_absent_identity_or_bad_collection_fails_before_database(catalog, method, path):
    call = catalog.api.simulate_request
    # The native DELETE route also accepts a globally unique reference without a collection.
    invalid = {"mode": "invalid"} if method == "DELETE" else {}
    assert call(method, path, params=invalid).status_code == 400
    assert call(method, path, params={"collection_id": "invalid"}).status_code == 400
    catalog.actor = None
    assert call(method, path).status_code == 401
    assert not catalog.sql


def test_version_lookup_requires_write_and_exact_s3_identity(catalog):
    path = f"/catalog/{catalog.collection}"
    params = {"source_bucket": "docs", "source_key": "file", "version_id": "v2"}
    assert catalog.api.simulate_get(path).status_code == 400
    catalog.allowed = False
    assert catalog.api.simulate_get(path, params=params).status_code == 403
    assert not catalog.sql
    catalog.allowed = True
    assert catalog.api.simulate_get(path, params=params).status_code == 404
    file_id = uuid4()
    catalog.row = (file_id, "f", "ready")
    result = catalog.api.simulate_get(path, params=params)
    assert result.json == {
        "logical_file_id": str(file_id),
        "external_ref_id": "f",
        "state": "ready",
    }
    assert catalog.sql[-1][1] == (catalog.collection, "docs", "file", "v2")


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("untracked", 404),
        ("gone", 410),
        ("foreign", 404),
        ("permission", 403),
        ("retained", 409),
        ("soft", 200),
        ("pending", 200),
    ],
)
def test_direct_restore_respects_retention_and_collection(catalog, kind, expected):
    if kind == "gone":
        catalog.deleted = ("hard_deleted", catalog.collection)
    elif kind == "pending":
        catalog.deleted = ("soft_deleted", catalog.collection)
    elif kind != "untracked":
        catalog.row = (uuid4(), uuid4() if kind == "foreign" else catalog.collection, uuid4(), "f")
    catalog.allowed = kind != "permission"
    if kind == "retained":
        catalog.retained = (1,)
    result = catalog.api.simulate_put("/files/f", params=catalog.params)
    assert result.status_code == expected
    writes = [s for s, _ in catalog.sql if s.startswith(("UPDATE", "DELETE"))]
    assert bool(writes) == (expected == 200)
    assert any("UPDATE document" in s for s in writes) == (kind == "soft")


def test_ingress_status_and_preview(catalog):
    catalog.actor.read_target = SimpleNamespace(file_id="f")
    result = catalog.api.simulate_get(
        "/files/f/content", params={**catalog.params, "view": "status"}
    )
    assert result.json == {"status": "parsing", "has_text": False, "has_preview": False}
    catalog.preview = True
    result = catalog.api.simulate_get(
        "/files/f/content", params={**catalog.params, "view": "preview"}
    )
    assert result.content == b"PDF"


def test_unregistered_delete_requires_real_domain(catalog):
    call = catalog.api.simulate_delete
    assert call("/files/f", params={"mode": "bad"}).status_code == 400
    assert call("/files/f").status_code == 400
    assert call("/files/f", params=catalog.params).status_code == 404
    catalog.domain = ("confidential",)
    assert call("/files/f", params=catalog.params).status_code == 202
    assert "INSERT INTO s3_external_file_tombstone" in catalog.sql[-1][0]
    assert catalog.sql[-1][1][:3] == ("f", "confidential", catalog.collection)


def test_membership_removes_legacy_alias(catalog):
    path = f"/links/{catalog.collection}"
    data = {"operation": "remove", "knowledge_id": "", "change_ref_ids": ["f"]}
    assert catalog.api.simulate_put(path, json=data).status_code == 400
    catalog.members = [(uuid4(), "f", {"OpenWebUI-Knowledge-Id": "kb"})]
    result = catalog.api.simulate_put(path, json={**data, "knowledge_id": "kb"})
    assert result.json["updated"] == 1
    assert catalog.sql[-1][1][0] == '{"OpenWebUI-Knowledge-Ids": []}'


def test_undelegated_restore_rejected_before_storage(catalog):
    assert catalog.api.simulate_get(f"/retention/{catalog.collection}").status_code == 404
    assert catalog.api.simulate_post("/files/f/restore").status_code == 403
    target = RemovalTarget("bad", "kb", "f", action="restore")
    catalog.actor = RequestUser(
        "alice", actor="open-webui", issuer="relrag-obo/open-webui", removal_target=target
    )
    assert (
        catalog.api.simulate_post("/files/f/restore", params={"collection_id": "bad"}).status_code
        == 400
    )


def test_already_retained_does_not_extend_deadline(catalog):
    catalog.row = (
        uuid4(),
        catalog.collection,
        uuid4(),
        None,
        "public",
        "ready",
        "docs",
        "__relrag_refs/openwebui/f.json",
        "v1",
        False,
        "f",
    )
    catalog.retained = (1,)
    assert catalog.api.simulate_delete("/files/f", params=catalog.params).status_code == 409
    target = RemovalTarget(str(catalog.collection), "kb", "f")
    catalog.actor = RequestUser(
        "alice", actor="open-webui", issuer="relrag-obo/open-webui", removal_target=target
    )
    catalog.expiry = (datetime(2030, 1, 1, tzinfo=UTC),)
    params = {**catalog.params, "mode": "trash", "knowledge_id": "kb"}
    result = catalog.api.simulate_delete("/files/f", params=params)
    assert result.json["expires_at"] == int(catalog.expiry[0].timestamp())
    assert not any(sql.startswith("INSERT") for sql, _ in catalog.sql)
    catalog.metadata = ({"OpenWebUI-Knowledge-Ids": ["kb"]},)
    assert catalog.api.simulate_delete("/files/f", params=params).status_code == 500
    assert not any(sql.startswith("UPDATE") for sql, _ in catalog.sql)
