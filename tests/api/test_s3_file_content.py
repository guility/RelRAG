from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID

import pytest

from relrag.infrastructure.persistence.postgres.s3_files import PostgresFileCatalog
from relrag.interfaces.api.resources.s3_files import S3FileResource


class _Cursor:
    def __init__(self, row=None):
        self.row = row

    async def fetchone(self):
        return self.row


class _Connection:
    def __init__(self, row):
        self.row = row
        self.statements = []

    async def execute(self, statement, params=None):
        normalized = " ".join(statement.split())
        self.statements.append((normalized, params))
        return _Cursor(self.row)


class _Pool:
    def __init__(self, row):
        self.connection_obj = _Connection(row)

    @asynccontextmanager
    async def connection(self):
        yield self.connection_obj


class _PermissionChecker:
    def __init__(self, allowed=True):
        self.allowed = allowed
        self.calls = []

    async def resolve_search_scope(self, *args):
        self.calls.append(args)
        return [args[1]] if self.allowed else []


class _Request:
    def __init__(self, collection_id, user=None):
        self.context = SimpleNamespace(user=user or SimpleNamespace(user_id="principal-1"))
        self.params = {"collection_id": collection_id}

    def get_param(self, name):
        return self.params.get(name)


@pytest.mark.asyncio
async def test_get_indexed_file_content_resolves_openwebui_reference_with_read_access():
    collection_id = UUID("c97613e4-5130-42fe-a956-19f24696d510")
    pool = _Pool(("Parsed HTML slide text",))
    permissions = _PermissionChecker()
    resource = S3FileResource(PostgresFileCatalog(pool), permissions)
    req = _Request(str(collection_id))
    resp = SimpleNamespace()

    await resource.on_get_content(req, resp, "openwebui-file-123")

    assert resp.status == "200 OK"
    assert resp.media == {"content": "Parsed HTML slide text"}
    assert permissions.calls == [("principal-1", collection_id)]
    query, params = pool.connection_obj.statements[0]
    assert "external_ref_id" in query
    assert "pack_collection" in query
    assert params == (
        collection_id,
        "openwebui-file-123",
        "openwebui-file-123",
        "openwebui-file-123",
    )


@pytest.mark.asyncio
async def test_get_indexed_file_content_rejects_users_without_read_access():
    collection_id = UUID("c97613e4-5130-42fe-a956-19f24696d510")
    pool = _Pool(("Parsed HTML slide text",))
    permissions = _PermissionChecker(allowed=False)
    resource = S3FileResource(PostgresFileCatalog(pool), permissions)
    req = _Request(str(collection_id))
    resp = SimpleNamespace()

    from relrag.interfaces.api.errors import APIError

    with pytest.raises(APIError) as denied:
        await resource.on_get_content(req, resp, "openwebui-file-123")
    assert denied.value.status == "403 Forbidden"
    assert denied.value.to_dict()["error"]["code"] == "PERMISSION_DENIED"
    assert pool.connection_obj.statements == []


@pytest.mark.asyncio
async def test_get_indexed_file_content_returns_not_found_until_ingestion_finishes():
    collection_id = UUID("c97613e4-5130-42fe-a956-19f24696d510")
    pool = _Pool(None)
    resource = S3FileResource(PostgresFileCatalog(pool), _PermissionChecker())
    req = _Request(str(collection_id))
    resp = SimpleNamespace()

    await resource.on_get_content(req, resp, "openwebui-file-123")

    assert resp.status == "404 Not Found"
    assert resp.media == {"error": "Logical file not found"}


@pytest.mark.asyncio
@pytest.mark.parametrize("state, inbox, expected", [
    ("pending", "processing", "pending"), ("failed", "pending", "retrying"),
    ("failed", "failed", "failed"), ("ready", "processed", "ready"),
    ("pending", "failed", "failed"), ("ready", "failed", "ready"),
])
async def test_status_preserves_available_text_during_retries(state, inbox, expected):
    req = _Request("c97613e4-5130-42fe-a956-19f24696d510")
    req.params["view"] = "status"
    resp = SimpleNamespace()
    resource = S3FileResource(PostgresFileCatalog(_Pool((None, state, inbox, False, True))), _PermissionChecker())
    await resource.on_get_content(req, resp, "managed")
    assert resp.media == {"status": expected, "has_preview": False, "has_text": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("state, status", [("ready", "200 OK"), ("pending", "409 Conflict")])
async def test_passages_read_only_published_scoped_chunks(state, status):
    from unittest.mock import AsyncMock

    req = _Request("c97613e4-5130-42fe-a956-19f24696d510")
    req.params.update(view="passages", knowledge_id="current")
    req.get_param_as_int = lambda name, **kwargs: kwargs["default"]
    pool = _Pool(None)
    pool.connection_obj.execute = AsyncMock(side_effect=[
        _Cursor(("target",state,None,False,True,"doc","logical")),
        SimpleNamespace(fetchall=AsyncMock(return_value=[("chunk","target",{"block":3})])),
    ])
    resp = SimpleNamespace()
    await S3FileResource(PostgresFileCatalog(pool), _PermissionChecker()).on_get_content(req,resp,"file")
    assert resp.status == status
    if state == "ready":
        assert resp.media["passages"][0]["chunk_id"] == "chunk"
        query, args = pool.connection_obj.execute.await_args.args
        assert "OpenWebUI-Knowledge-Ids" in query and args[-2:] == ("current","current")
    else:
        assert pool.connection_obj.execute.await_count == 1
