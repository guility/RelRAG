"""The staged S3 reference protects a blob without pinning a SQL connection."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from relrag.application.use_cases.document.load_document import SourceConflict
from relrag.infrastructure.persistence.postgres.unit_of_work import PostgresUnitOfWork
from relrag.infrastructure.s3_ingestion.worker import S3IngestionWorker


class Pool:
    def __init__(self):
        self.in_use = 0
        self.calls = []
        self.rows = {}

    @asynccontextmanager
    async def connection(self):
        self.in_use += 1
        try:
            yield self
        finally:
            self.in_use -= 1

    @asynccontextmanager
    async def transaction(self):
        yield

    async def commit(self):
        pass

    async def execute(self, sql, params=()):
        self.calls.append((" ".join(sql.split()), params))
        row = next((value for key, value in self.rows.items() if key in sql), None)
        return SimpleNamespace(fetchone=AsyncMock(return_value=row), fetchall=AsyncMock(return_value=[]))


def setup_worker():
    worker = object.__new__(S3IngestionWorker)
    worker.pool = Pool()
    worker.pool.rows["INSERT INTO logical_file"] = (uuid4(),)
    worker.domain = SimpleNamespace(name="public", dedup_secret=b"test")
    worker.collection_id = uuid4()
    worker._read_object_version = Mock(return_value=(b"document", "text/plain", {}))
    worker._get_logical_file = AsyncMock(return_value=None)
    worker._ensure_canonical_blob = AsyncMock()
    worker.load_document = AsyncMock()
    worker._cleanup_ingress_version = AsyncMock()
    return worker


async def ingest(worker):
    await worker._ingest_version("ingress", "file.txt", {"VersionId": "v1"})


@pytest.mark.parametrize("outcome", ["ready", "failure", "superseded"])
async def test_returns_connection_after_durable_stage_and_checks_attempt_on_completion(outcome):
    worker = setup_worker()

    async def index(user, data, *, source):
        assert worker.pool.in_use == 0
        assert "pg_advisory_xact_lock" in worker.pool.calls[0][0]
        _, params = next(call for call in worker.pool.calls if "INSERT INTO logical_file" in call[0])
        assert params[-3].obj["attempt"] == source.ingest_attempt
        if outcome == "failure":
            raise ValueError("provider busy")
        uow = PostgresUnitOfWork(worker.pool)
        uow._conn = worker.pool
        if outcome == "ready":
            worker.pool.rows["UPDATE logical_file AS lf"] = (source.file_id,)
        await uow.publish_extraction(source, worker.collection_id, uuid4())

    worker.load_document.execute.side_effect = index
    if outcome != "ready":
        with pytest.raises(SourceConflict if outcome == "superseded" else ValueError):
            await ingest(worker)
        worker._cleanup_ingress_version.assert_not_awaited()
    else:
        await ingest(worker)
        worker._cleanup_ingress_version.assert_awaited_once()
    query, args = worker.pool.calls[-1]
    assert "extraction->>'attempt'" in query
    assert worker.load_document.execute.await_args.kwargs["source"].ingest_attempt in args
    assert worker.pool.in_use == 0


async def test_cancelled_embedding_cannot_keep_a_pool_slot_or_remove_the_original():
    worker = setup_worker()
    started = asyncio.Event()

    async def index(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    worker.load_document.execute.side_effect = index
    task = asyncio.create_task(ingest(worker))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert worker.pool.in_use == 0
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert all("state='failed'" not in sql for sql, _ in worker.pool.calls)
    worker._cleanup_ingress_version.assert_not_awaited()


async def test_replay_keeps_the_unindexed_original_for_restore():
    worker = setup_worker()
    worker._get_logical_file.return_value = {
        "state": "soft_deleted", "source_object_deleted": False, "document_id": None
    }
    await ingest(worker)
    worker._cleanup_ingress_version.assert_not_awaited()
    worker._read_object_version.assert_not_called()


@pytest.mark.parametrize("deleted", [False, True])
async def test_hard_delete_observes_publication_or_concurrent_cleanup(deleted):
    worker = setup_worker()
    document = uuid4()
    worker.pool.rows["DELETE FROM logical_file"] = (document, "blob") if deleted else None
    await worker._hard_delete_file({"id": uuid4(), "document_id": None, "blob_key": "blob"})
    assert "pg_advisory_xact_lock" in worker.pool.calls[0][0]
    assert worker.pool.calls[0][1] == ("public:blob",)
    sql, _ = worker.pool.calls[1]
    assert "NOT source_object_deleted" in sql and "RETURNING document_id, blob_key" in sql
    if deleted:
        assert worker.pool.calls[2][1] == (document, document)
        assert worker.pool.calls[-1][1][:2] == ("public", "blob")
    else:
        assert len(worker.pool.calls) == 2


async def test_cancellation_waits_for_a_running_blob_delete_before_unlocking():
    import threading

    worker = setup_worker()
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def delete_object(**kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(2)

    class OutboxPool(Pool):
        async def execute(self, sql, params=()):
            result = await super().execute(sql, params)
            if "SELECT id, blob_key FROM s3_blob_delete_outbox" in sql:
                result.fetchall.return_value = [(1, "blobs/a")]
            return result

    worker.pool = OutboxPool()
    worker.domain.blob_bucket = "blobs"
    worker.s3 = SimpleNamespace(delete_object=delete_object)
    task = asyncio.create_task(worker._process_blob_delete_outbox())
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        await asyncio.sleep(0.01)
        assert worker.pool.in_use == 1
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert worker.pool.in_use == 0


async def test_reconciliation_must_not_replace_an_active_inbox_attempt():
    worker = setup_worker()
    await ingest(worker)
    query, params = next(call for call in worker.pool.calls if "INSERT INTO logical_file" in call[0])
    assert "FROM s3_event_inbox" in query
    assert "e.state='processing'" in query
    assert "e.next_attempt_at>clock_timestamp()" in query
    assert params[-1] is None


@pytest.mark.parametrize("outcome", ["ready", "retired", "invalid", "hash", "missing", "foreign", "legacy", "superseded"])
async def test_worker_republishes_pending_original_only_for_current_manifest(outcome):
    import hashlib
    import io
    import json

    from botocore.exceptions import ClientError

    worker = setup_worker()
    worker.domain.blob_bucket = "objects"
    worker.s3 = Mock()
    del worker._ensure_canonical_blob
    key = "__relrag_refs/openwebui/new.json"
    pending = "pending/openwebui/new/" + "b" * 32
    original = b"another upload"
    manifest = {
        "blob_key": "blobs/previous",
        "pending_key": pending,
        "external_ref_id": "new",
        "filename": "new.txt",
        "sha256": hashlib.sha256(original).hexdigest(),
    }
    if outcome == "retired":
        worker.pool.rows["SELECT state FROM s3_external_file_tombstone"] = ("hard_deleted",)
    elif outcome == "invalid":
        manifest["blob_key"] = "uploads/not-managed"
    elif outcome == "foreign":
        key = "different.json"
    elif outcome == "missing":
        manifest.pop("external_ref_id")
    elif outcome == "hash":
        manifest["sha256"] = "a" * 64
    elif outcome == "legacy":
        manifest.pop("pending_key")
    worker._read_object_version.return_value = (json.dumps(manifest), None, {"relrag-manifest":"1"})
    missing = ClientError({"Error":{"Code":"404"}}, "GetObject")
    worker.s3.head_object.side_effect = missing
    worker.s3.get_object.side_effect = lambda Bucket, Key: (
        {"Body": io.BytesIO(original)} if Key == pending or outcome == "legacy"
        else (_ for _ in ()).throw(missing)
    )
    version = {"VersionId":"v1", "IsLatest":outcome != "superseded"}
    if outcome in {"invalid", "hash", "missing", "foreign"}:
        with pytest.raises(ValueError):
            await worker._ingest_version("ingress", key, version)
        worker.load_document.execute.assert_not_awaited()
        worker.s3.put_object.assert_not_called()
        return
    await worker._ingest_version("ingress", key, version)
    queued = [args[1] for sql,args in worker.pool.calls if "INSERT INTO s3_blob_delete_outbox" in sql]
    if outcome in {"retired","superseded"}:
        assert queued == (["blobs/previous", pending] if outcome=="retired" else [])
        worker.s3.get_object.assert_not_called()
        worker.load_document.execute.assert_not_awaited()
        return
    assert worker.s3.put_object.call_args.kwargs["Body"] == original
    assert worker.load_document.execute.await_args.args[1].content == original.decode()
    assert queued == ([] if outcome=="legacy" else [pending])
    if queued:
        statements = [sql for sql, args in worker.pool.calls]
        assert next(i for i,q in enumerate(statements) if "INSERT INTO logical_file" in q) < next(
            i for i,q in enumerate(statements) if "INSERT INTO s3_blob_delete_outbox" in q
        )
