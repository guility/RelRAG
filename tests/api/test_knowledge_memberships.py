"""Contract between the Open WebUI reindex operation and RelRAG."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import falcon
import pytest

from relrag.domain.value_objects import PermissionAction
from relrag.infrastructure.persistence.postgres.s3_files import PostgresFileCatalog
from relrag.interfaces.api.middleware.auth import RequestUser
from relrag.interfaces.api.resources.s3_files import S3FileResource


@pytest.fixture
def client():
    collection = uuid4()
    permissions = AsyncMock()
    permissions.resolve_search_scope.return_value = [collection]
    permissions.check.return_value = False
    pool = MagicMock()
    conn = MagicMock()
    pool.connection.return_value.__aenter__.return_value = conn
    rows = []
    conn.execute = AsyncMock(return_value=SimpleNamespace(fetchall=AsyncMock(return_value=rows)))
    user = RequestUser("reader", actor="open-webui", issuer="relrag-obo/open-webui")

    async def sync(ids, **options):
        body = {"knowledge_id": "kb", **options}
        if ids is not None:
            body["external_ref_ids"] = ids
        req = SimpleNamespace(
            context=SimpleNamespace(user=user), get_media=AsyncMock(return_value=body)
        )
        resp = SimpleNamespace()
        await S3FileResource(PostgresFileCatalog(pool), permissions).on_put_knowledge_memberships(
            req, resp, str(collection)
        )
        return resp

    return SimpleNamespace(
        user=user, permissions=permissions, collection=collection, sync=sync, rows=rows, conn=conn
    )


async def test_strict_missing_reference_does_not_change_any_links(client):
    # The number of locked rows can equal the expected count even when the IDs differ.
    client.rows.extend(
        [
            (uuid4(), "new", {}),
            (uuid4(), "old", {"OpenWebUI-Knowledge-Ids": ["kb", "other"]}),
        ]
    )
    resp = await client.sync(["new", "missing"], require_ready=True)
    assert resp.status == falcon.HTTP_409
    client.conn.execute.assert_awaited_once()
    assert "FOR UPDATE" in client.conn.execute.await_args.args[0]


async def test_strict_adds_ready_reference_while_preserving_other_bases(client):
    client.rows.append((uuid4(), "file", {"OpenWebUI-Knowledge-Ids": ["other"]}))
    resp = await client.sync(["file"], require_ready=True)
    assert resp.status == falcon.HTTP_200
    assert resp.media == {"knowledge_id": "kb", "updated": 1, "matched": 1}
    assert json.loads(client.conn.execute.await_args.args[1][0]) == {
        "OpenWebUI-Knowledge-Ids": ["other", "kb"]
    }


@pytest.mark.parametrize("via_gateway", [True, False])
async def test_strict_repeated_sync_counts_ready_references_not_updates(client, via_gateway):
    client.user.via_passthrough = via_gateway
    client.rows.append((uuid4(), "keep", {"OpenWebUI-Knowledge-Id": "kb"}))
    resp = await client.sync(["keep", "keep"], require_ready=True)
    assert resp.status == falcon.HTTP_200
    assert resp.media == {"knowledge_id": "kb", "updated": 0, "matched": 1}
    client.conn.execute.assert_awaited_once()
    client.permissions.check.assert_not_awaited()


async def test_strict_empty_snapshot_removes_only_this_base(client):
    client.rows.append((uuid4(), "old", {"OpenWebUI-Knowledge-Ids": ["kb", "other"]}))
    resp = await client.sync([], require_ready=True)
    assert resp.status == falcon.HTTP_200
    assert resp.media == {"knowledge_id": "kb", "updated": 1, "matched": 0}
    assert json.loads(client.conn.execute.await_args.args[1][0]) == {
        "OpenWebUI-Knowledge-Ids": ["other"]
    }


@pytest.mark.parametrize("flag", ["false", 1, None])
async def test_strict_flag_requires_boolean(client, flag):
    resp = await client.sync([], require_ready=flag)
    assert resp.status == falcon.HTTP_400
    client.conn.execute.assert_not_awaited()


@pytest.mark.parametrize("options", [{}, {"require_ready": False}, {"require_ready": True}])
async def test_direct_client_requires_write_even_for_empty_snapshot(client, options):
    client.user.actor = client.user.issuer = None
    assert (await client.sync([], **options)).status == falcon.HTTP_403
    client.permissions.check.assert_awaited_once_with(
        "reader", client.collection, PermissionAction.WRITE
    )
    client.conn.execute.assert_not_awaited()
    client.permissions.check.return_value = True
    resp = await client.sync([], **options)
    assert resp.status == falcon.HTTP_200
    if not options.get("require_ready"):
        assert resp.media == {"knowledge_id": "kb", "updated": 0}


async def test_delegation_still_requires_collection_access(client):
    client.permissions.resolve_search_scope.return_value = []
    resp = await client.sync([], require_ready=True)
    assert resp.status == falcon.HTTP_403
    client.conn.execute.assert_not_awaited()


async def test_anonymous_cannot_modify_public_memberships(client):
    client.user.actor = client.user.issuer = None
    client.user.user_id = "anonymous"
    resp = await client.sync([])
    assert resp.status == falcon.HTTP_401
    client.permissions.resolve_search_scope.assert_not_awaited()
    client.conn.execute.assert_not_awaited()


@pytest.mark.parametrize("operation", ["add", "remove"])
async def test_change_requires_existing_manifest_before_changing_links(client, operation):
    # A source queued in SeaweedFS may still be missing here. A successful
    # detach now could resurrect that link later when the worker publishes it.
    resp = await client.sync(None, operation=operation, change_ref_ids=["queued"])
    assert resp.status == falcon.HTTP_409
    client.conn.execute.assert_awaited_once()


@pytest.mark.parametrize("operation", ["add", "remove"])
async def test_change_only_touches_requested_files(client, operation):
    previous = ["other", "kb"] if operation == "remove" else ["other"]
    client.rows.append((uuid4(), "file", {"OpenWebUI-Knowledge-Ids": previous}))
    resp = await client.sync(None, operation=operation, change_ref_ids=["file"])
    assert resp.status == falcon.HTTP_200
    assert resp.media == {"knowledge_id": "kb", "updated": 1, "matched": 1, "operation": operation}
    params = client.conn.execute.await_args_list[0].args[1]
    assert params["refs"] == ["file"] and not params["replace"]
    assert params["strict"] == (operation == "add")
    assert json.loads(client.conn.execute.await_args.args[1][0]) == {
        "OpenWebUI-Knowledge-Ids": ["other"] if operation == "remove" else ["other", "kb"]
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"operation": "remove", "external_ref_ids": []},
        {"operation": "add", "change_ref_ids": ["file"], "external_ref_ids": []},
        {"operation": "remove", "change_ref_ids": []},
        {"operation": "unknown", "change_ref_ids": ["file"]},
        {"change_ref_ids": ["file"], "external_ref_ids": []},
    ],
)
async def test_ambiguous_changes_never_replace_the_snapshot(client, payload):
    resp = await client.sync(None, **payload)
    assert resp.status == falcon.HTTP_400
    client.conn.execute.assert_not_awaited()
