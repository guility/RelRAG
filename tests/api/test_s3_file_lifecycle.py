import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from relrag.infrastructure.persistence.postgres.s3_files import PostgresFileCatalog
from relrag.interfaces.api.resources.s3_files import S3FileResource


class _Cursor:
    def __init__(self, row=None):
        self.row = row

    async def fetchone(self):
        return self.row


class _Transaction:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False


class _Connection:
    def __init__(self, logical_file):
        self.logical_file = logical_file
        self.removed_document = logical_file[2] if logical_file else None
        self.statements = []

    def transaction(self):
        return _Transaction()

    async def execute(self, statement, params=None):
        normalized = " ".join(statement.split())
        self.statements.append((normalized, params))
        if "FROM logical_file WHERE external_ref_id" in normalized:
            return _Cursor(self.logical_file)
        if "DELETE FROM logical_file" in normalized and "RETURNING document_id" in normalized:
            return _Cursor((self.removed_document,))
        return _Cursor()


class _Pool:
    def __init__(self, logical_file):
        self.connection_obj = _Connection(logical_file)

    @asynccontextmanager
    async def connection(self):
        yield self.connection_obj


class _PermissionChecker:
    async def check(self, *_args):
        return True

    async def resolve_search_scope(self, _user_id, collection_id):
        return [collection_id]


class _Request:
    def __init__(self, params):
        self.context = SimpleNamespace(user=SimpleNamespace(user_id="local-smoke"))
        self.params = params

    def get_param(self, name):
        return self.params.get(name)


class _MembershipRequest(_Request):
    def __init__(self, body, params=None):
        super().__init__(params or {})
        self.body = body

    async def get_media(self):
        return self.body


def _logical_file(*, external_ref_id, source_object_deleted):
    return (
        uuid4(),
        UUID("c97613e4-5130-42fe-a956-19f24696d510"),
        uuid4(),
        "blobs/test-content-addressed-key",
        "public",
        "ready",
        "relrag-ingress",
        "smoke/test.txt",
        "version-1",
        source_object_deleted,
        external_ref_id,
    )


@pytest.mark.asyncio
async def test_hard_delete_direct_s3_file_does_not_leave_a_tombstone():
    row = _logical_file(external_ref_id=None, source_object_deleted=True)
    pool = _Pool(row)
    resource = S3FileResource(PostgresFileCatalog(pool), _PermissionChecker())
    req = _Request({"mode": "hard", "collection_id": str(row[1])})
    resp = SimpleNamespace()

    await resource.on_delete(req, resp, str(row[0]))

    statements = [statement for statement, _ in pool.connection_obj.statements]
    assert resp.status == "202 Accepted"
    assert not any("INSERT INTO s3_external_file_tombstone" in sql for sql in statements)
    assert any("DELETE FROM s3_external_file_tombstone" in sql for sql in statements)
    assert not any("INSERT INTO s3_source_delete_outbox" in sql for sql in statements)
    lock = next(i for i, sql in enumerate(statements) if "pg_advisory_xact_lock" in sql)
    assert lock < next(i for i, sql in enumerate(statements) if "DELETE FROM logical_file" in sql)
    assert pool.connection_obj.statements[lock][1] == (f"{row[4]}:{row[3]}",)


async def test_hard_delete_removes_document_published_after_permission_lookup():
    row = list(_logical_file(external_ref_id="owui-file-123", source_object_deleted=False))
    row[2], row[5] = None, "pending"
    pool = _Pool(row)
    published = uuid4()
    pool.connection_obj.removed_document = published
    resource = S3FileResource(PostgresFileCatalog(pool), _PermissionChecker())
    request = _Request({"mode": "hard", "collection_id": str(row[1])})

    await resource.on_delete(request, SimpleNamespace(), str(row[0]))

    assert any(
        "DELETE FROM document" in sql and params == (published, published)
        for sql, params in pool.connection_obj.statements
    )


@pytest.mark.asyncio
async def test_hard_delete_pending_manifest_links_tombstone_to_source_outbox():
    row = _logical_file(external_ref_id="owui-file-123", source_object_deleted=False)
    pool = _Pool(row)
    resource = S3FileResource(PostgresFileCatalog(pool), _PermissionChecker())
    req = _Request({"mode": "hard", "collection_id": str(row[1])})
    resp = SimpleNamespace()

    await resource.on_delete(req, resp, str(row[0]))

    statements = pool.connection_obj.statements
    tombstone = next(params for sql, params in statements if "INSERT INTO s3_external_file_tombstone" in sql)
    source_outbox = next(params for sql, params in statements if "INSERT INTO s3_source_delete_outbox" in sql)
    assert resp.status == "202 Accepted"
    assert tombstone[0] == "owui-file-123"
    assert source_outbox[4] == "owui-file-123"


@pytest.mark.asyncio
async def test_knowledge_membership_sync_adds_and_removes_current_knowledge_id():
    class MembershipCursor:
        async def fetchall(self):
            return [
                (uuid4(), "file-current", {"source": "upload"}),
                (uuid4(), "file-removed", {"OpenWebUI-Knowledge-Ids": ["knowledge-id", "other-id"]}),
            ]

    class MembershipConnection:
        def __init__(self):
            self.updates = []

        def transaction(self):
            return _Transaction()

        async def execute(self, statement, params=None):
            if "SELECT id, external_ref_id, metadata FROM logical_file" in statement:
                self.sync_params = params
                return MembershipCursor()
            if "UPDATE logical_file SET metadata" in statement:
                self.updates.append(json.loads(params[0]))
            return _Cursor()

    class MembershipPool:
        def __init__(self):
            self.connection_obj = MembershipConnection()

        @asynccontextmanager
        async def connection(self):
            yield self.connection_obj

    collection_id = "c97613e4-5130-42fe-a956-19f24696d510"
    pool = MembershipPool()
    resource = S3FileResource(PostgresFileCatalog(pool), _PermissionChecker())
    req = _MembershipRequest(
        {"knowledge_id": "knowledge-id", "external_ref_ids": ["file-current"]}
    )
    resp = SimpleNamespace()

    await resource.on_put_knowledge_memberships(req, resp, collection_id)

    assert resp.status == "200 OK"
    assert resp.media == {"knowledge_id": "knowledge-id", "updated": 2}
    assert pool.connection_obj.updates == [
        {"source": "upload", "OpenWebUI-Knowledge-Ids": ["knowledge-id"]},
        {"OpenWebUI-Knowledge-Ids": ["other-id"]},
    ]
