"""Delegated deletion is restricted to the last membership of a managed upload."""

import secrets
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import falcon.asgi
import pytest
from falcon.testing import TestClient as Client

from relrag.infrastructure.auth.obo import RemovalTarget, issue_obo_assertion, verify_obo_assertion
from relrag.infrastructure.persistence.postgres.s3_files import PostgresFileCatalog
from relrag.interfaces.api.middleware.auth import AuthMiddleware
from relrag.interfaces.api.resources.s3_files import S3FileResource


@pytest.fixture
def api():
    secret = secrets.token_urlsafe(40)
    collection, kb, file = uuid4(), str(uuid4()), str(uuid4())
    target = RemovalTarget(str(collection), kb, file)
    row = (uuid4(), collection, uuid4(), "blobs/key", "public", "ready", "ingress",
           f"__relrag_refs/openwebui/{file}.json", "v1", False, file)
    state = SimpleNamespace(row=row, metadata={"OpenWebUI-Knowledge-Id": kb}, shared=False)
    pool, permissions = MagicMock(), AsyncMock()
    conn = pool.connection.return_value.__aenter__.return_value
    conn.transaction = MagicMock()
    permissions.check.return_value = False
    permissions.resolve_search_scope.return_value = [collection]

    async def execute(sql, args):
        result = None
        if "SELECT f.id FROM logical_file f" in sql and "jsonb_build_array" in sql:
            if getattr(state, "restored", False) and kb in args:
                result = (row[0],)
        elif "knowledge_trash_days" in sql and "INSERT" not in sql:
            if "UPDATE collection" in sql:
                state.days = args[0]
            result = (getattr(state, "days", 45),)
        elif "SELECT f.id, f.document_id, t.previous_state" in sql:
            if args[2] == kb and getattr(state, "restorable", True):
                result = (row[0], row[2], "ready")
        elif "INSERT INTO knowledge_file_trash" in sql:
            result = (datetime.now(UTC) + timedelta(days=45),)
        elif "FROM knowledge_file_trash" in sql:
            result = None
        elif "FOR UPDATE" in sql:
            result = (state.metadata,) if state.metadata is not None else None
        elif "FROM logical_file WHERE external_ref_id" in sql:
            result = state.row
        elif "RETURNING document_id" in sql:
            result = (row[2],)
        elif "SELECT 1 FROM logical_file" in sql and state.shared:
            result = (1,)
        return SimpleNamespace(fetchone=AsyncMock(return_value=result))

    conn.execute = AsyncMock(side_effect=execute)
    app = falcon.asgi.App(middleware=[AuthMiddleware(verify_obo_assertion, obo_secret=secret)])
    resource = S3FileResource(PostgresFileCatalog(pool), permissions)
    app.add_route("/v1/external/files/{file_reference}", resource)
    app.add_route("/v1/external/files/{file_reference}/restore", resource, suffix="restore")
    app.add_route("/v1/external/files/retention/{collection_id}", resource, suffix="retention")
    client = Client(app)
    url = f"/v1/external/files/{file}"

    def remove(scope=target, path=url, mode="trash", index=collection, actor="open-webui"):
        token = issue_obo_assertion(
            principal_id="alice", actor=actor, issuer="relrag-obo/open-webui", secret=secret,
            removal_target=scope,
        )
        return client.simulate_delete(
            path, params={"mode": mode, "collection_id": str(index)},
            headers={"Authorization": "Bearer relrag-obo-required", "X-RelRAG-OBO": token},
        )

    def restore(knowledge=kb, action="restore"):
        token = issue_obo_assertion(
            principal_id="new-editor", actor="open-webui", issuer="relrag-obo/open-webui", secret=secret,
            removal_target=RemovalTarget(str(collection), knowledge, file, action=action),
        )
        return client.simulate_post(
            url + "/restore", params={"mode": "restore", "collection_id": str(collection)}, json={},
            headers={"Authorization": "Bearer relrag-obo-required", "X-RelRAG-OBO": token},
        )

    def retention(days=None):
        token = issue_obo_assertion(
            principal_id="admin", actor="open-webui", issuer="relrag-obo/open-webui", secret=secret,
        )
        path = f"/v1/external/files/retention/{collection}"
        headers = {"Authorization": "Bearer relrag-obo-required", "X-RelRAG-OBO": token}
        if days is None:
            return client.simulate_get(path, headers=headers)
        return client.simulate_post(path, headers=headers, json={"days": days})

    def sql():
        return " ".join(call.args[0] for call in conn.execute.await_args_list)

    return SimpleNamespace(**locals())


def test_only_index_admin_can_configure_retention_days(api):
    assert api.retention().status_code == 403
    assert api.retention(7).status_code == 403
    api.permissions.check.return_value = True
    assert api.retention().json == {"days": 45}
    for days in (False, 0, -1, 3651, "5"):
        assert api.retention(days).status_code == 400
    assert api.retention(12).status_code == 200
    assert api.retention().json == {"days": 12}


def test_last_reference_is_restorable_and_never_queued_for_immediate_deletion(api):
    api.state.metadata["OpenWebUI-Knowledge-Ids"] = [api.kb]
    result = api.remove()
    assert result.status_code == 200
    assert result.json["mode"] == "trash" and result.json["indexed"] is True
    assert abs(result.json["expires_at"] - datetime.now(UTC).timestamp() - 45 * 86400) < 5
    sql = api.sql()
    assert sql.index("FOR UPDATE") < sql.index("INSERT INTO knowledge_file_trash")
    assert "soft_deleted" in sql and "UPDATE document" in sql
    assert "DELETE FROM logical_file" not in sql and "delete_outbox" not in sql
    api.permissions.check.assert_not_awaited()


def test_recheck_membership_under_lock_before_any_writes(api):
    for metadata in (
        None, {}, {"OpenWebUI-Knowledge-Id": "other"},
        {"OpenWebUI-Knowledge-Ids": [api.kb, "other"]},
        {"OpenWebUI-Knowledge-Id": "other", "OpenWebUI-Knowledge-Ids": [api.kb]},
        {"OpenWebUI-Knowledge-Id": api.kb, "OpenWebUI-Knowledge-Ids": "invalid"},
    ):
        api.state.metadata = metadata
        assert api.remove().status_code == 409
    assert "FOR UPDATE" in api.sql() and "INSERT INTO" not in api.sql()
    assert "DELETE FROM" not in api.sql()


def test_independent_attachment_keeps_original_blob(api):
    scoped = RemovalTarget(str(api.collection), api.kb, api.file, keep_blob=True)
    assert api.remove(scope=scoped).status_code == 200
    assert "DELETE FROM logical_file" not in api.sql() and "s3_blob_delete_outbox" not in api.sql()
    saved = next(c for c in api.conn.execute.await_args_list if "INSERT INTO knowledge_file_trash" in c.args[0])
    assert True in saved.args[1]


def test_no_general_delete_or_other_target(api):
    assert api.remove(scope=None).status_code == 403
    assert api.remove(mode="if_last").status_code == 403
    assert api.remove(mode="hard").status_code == 403
    assert api.remove(mode="soft").status_code == 403
    assert api.remove(path=api.url + "2").status_code == 403
    assert api.remove(index=uuid4()).status_code == 403
    assert api.remove(actor="other").status_code in (401, 403)
    api.conn.execute.assert_not_awaited()
    api.permissions.resolve_search_scope.return_value = []
    assert api.remove().status_code == 403
    assert "DELETE FROM" not in api.sql()


def test_only_current_editor_of_retained_membership_can_restore(api):
    assert api.restore(action="trash").status_code == 403
    assert api.restore(knowledge="elsewhere").status_code == 404
    assert "UPDATE logical_file" not in api.sql()
    response = api.restore()
    assert response.status_code == 200
    assert response.json == {"status": "restored", "file_id": api.file, "knowledge_id": api.kb}
    assert "UPDATE document" in api.sql() and "DELETE FROM knowledge_file_trash" in api.sql()
    assert "OpenWebUI-Knowledge-Ids" in api.sql()


def test_restore_retries_after_lost_response_only_acknowledge_the_same_membership(api):
    api.state.restorable = False
    api.state.restored = True
    assert api.restore().status_code == 200
    assert api.restore(knowledge="elsewhere").status_code == 404
    assert "UPDATE logical_file" not in api.sql()


def test_expired_or_unauthorized_restore_is_closed(api):
    api.state.restorable = False
    assert api.restore().status_code == 404
    assert "UPDATE logical_file" not in api.sql()
    api.permissions.resolve_search_scope.return_value = []
    assert api.restore().status_code == 403


def test_no_local_id_substitution_or_unregistered_tombstone(api):
    for row in (None, (*api.row[:-1], "other"), (*api.row[:7], "other", *api.row[8:])):
        api.state.row = row
        assert api.remove().status_code == 409
    assert "INSERT INTO" not in api.sql() and "DELETE FROM" not in api.sql()
