"""Broker-free discovery must use the same durable, version-bound work queue."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from relrag.infrastructure.s3_ingestion import app, polling
from relrag.infrastructure.s3_ingestion import worker as worker_module
from relrag.infrastructure.s3_ingestion.worker import S3IngestionWorker


@pytest.mark.parametrize("value", ["0", "-1", "0.1", ""])
def test_invalid_interval_cannot_silently_enable_the_broker(monkeypatch, value):
    monkeypatch.setenv("RELRAG_S3_POLL_INTERVAL_SECONDS", value)
    with pytest.raises(ValueError, match="RELRAG_S3_POLL_INTERVAL_SECONDS"):
        polling.poll_interval()


@pytest.mark.parametrize("poll", [False, True])
async def test_worker_entrypoint_only_starts_kafka_by_default(monkeypatch, poll):
    monkeypatch.delenv("RELRAG_S3_POLL_INTERVAL_SECONDS", raising=False)
    if poll:
        monkeypatch.setenv("RELRAG_S3_POLL_INTERVAL_SECONDS", "2")
    pool = AsyncMock()
    domain = SimpleNamespace(collection_id=str(uuid4()))
    consumer = AsyncMock()
    poller = AsyncMock()
    monkeypatch.setattr(app, "get_settings", Mock())
    monkeypatch.setattr(app, "create_pool", Mock(return_value=pool))
    monkeypatch.setattr(app, "load_domain_configs", lambda: [domain])
    monkeypatch.setattr(app, "create_embedding_provider", Mock())
    monkeypatch.setattr(worker_module, "_make_client", Mock())
    monkeypatch.setattr(worker_module, "poll_versions", poller)
    registrar = AsyncMock()
    monkeypatch.setattr(worker_module, "register_manifests", registrar)
    monkeypatch.setattr(S3IngestionWorker, "_verify_buckets", Mock())
    monkeypatch.setattr(S3IngestionWorker, "_ensure_worker_permission", AsyncMock())
    monkeypatch.setattr(S3IngestionWorker, "_consume_events", AsyncMock())
    monkeypatch.setattr(S3IngestionWorker, "_refresh_loop", AsyncMock())
    monkeypatch.setattr(app, "consume_domain_events", consumer)
    await app._run()
    S3IngestionWorker._consume_events.assert_awaited_once()
    registrar.assert_awaited_once()
    S3IngestionWorker._refresh_loop.assert_awaited_once()
    assert consumer.await_count == int(not poll)
    assert poller.await_count == int(poll)
    if poll:
        assert poller.await_args.args[1] == 2


def make_worker():
    conn = AsyncMock()

    @asynccontextmanager
    async def connection():
        yield conn

    worker = object.__new__(S3IngestionWorker)
    worker.pool = SimpleNamespace(connection=connection)
    worker.domain = SimpleNamespace(name="public", ingress_bucket="ingress")
    worker.s3 = Mock()
    worker.poll_interval = 2
    return worker, conn


async def test_empty_poll_is_one_listing_without_database_or_object_reads():
    worker, conn = make_worker()
    worker.s3.list_object_versions.return_value = {}
    await polling.poll_once(worker)
    worker.s3.list_object_versions.assert_called_once_with(Bucket="ingress", MaxKeys=1000)
    worker.s3.get_object.assert_not_called()
    conn.execute.assert_not_called()


async def test_old_manifest_is_ignored_and_stuck_page_does_not_busy_loop():
    worker, conn = make_worker()
    worker.s3.list_object_versions.return_value = {
        "Versions": [
            {"Key": "__relrag_refs/openwebui/id.json", "VersionId": "old", "IsLatest": False}
        ],
        "IsTruncated": True,
        "NextKeyMarker": "id",
    }
    with pytest.raises(RuntimeError, match="did not advance"):
        await polling.poll_once(worker)
    assert worker.s3.list_object_versions.call_count == 2
    conn.execute.assert_not_called()


async def test_paged_poll_replays_same_identity_and_preserves_failed_or_deleted_files():
    worker, conn = make_worker()
    first = {"Key": "file", "VersionId": "v1", "IsLatest": False}
    last = {"Key": "file", "VersionId": "v2", "IsLatest": True}
    worker.s3.list_object_versions.side_effect = [
        {
            "Versions": [first],
            "IsTruncated": True,
            "NextKeyMarker": "file",
            "NextVersionIdMarker": "v1",
        },
        {"Versions": [last]},
        {"Versions": [first, last]},
    ]
    await polling.poll_once(worker)
    await polling.poll_once(worker)
    assert worker.s3.list_object_versions.call_args_list[1].kwargs["VersionIdMarker"] == "v1"
    a, b, replay = conn.execute.await_args_list
    sql, args = replay.args
    assert args[4] == a.args[1][4] + b.args[1][4]
    assert len(set(args[4])) == 2
    assert "ON CONFLICT" in sql and "e.state = 'processed'" in sql
    assert "'soft_deleted'" in sql and "s3_external_file_tombstone" in sql
    assert "failed" in sql


async def test_poll_retry_processes_only_the_claimed_version():
    worker, _ = make_worker()
    worker._ingest_version = AsyncMock()
    worker._restore_s3_soft_deleted_key = AsyncMock()
    worker._hard_delete_missing_versions = AsyncMock()
    failed = {"Key": "file", "VersionId": "v1"}
    current = {"Key": "file", "VersionId": "v2", "IsLatest": True}
    worker.s3.list_object_versions.return_value = {"Versions": [failed, current]}
    await worker.process_event(
        {
            "is_directory": False,
            "bucket": "ingress",
            "object_path": "file",
            "source_version_id": "v2",
            "event_type": "create",
            "claim": "lease",
        }
    )
    worker._ingest_version.assert_awaited_once_with("ingress", "file", current, claim="lease")
    worker._hard_delete_missing_versions.assert_awaited_once_with("ingress", "file", {"v1", "v2"})


async def test_periodic_reconciliation_preserves_deletes_without_racing_the_poller():
    worker, _ = make_worker()
    worker.s3.list_object_versions.return_value = {
        "Versions": [{"Key": "file", "VersionId": "v1"}],
        "DeleteMarkers": [{"Key": "file", "IsLatest": True}],
    }
    worker._get_reconcile_cursor = AsyncMock(return_value=(None, None, "start"))
    for method in (
        "_ingest_version",
        "_mark_reconciled_versions",
        "_soft_delete_key",
        "_save_reconcile_cursor",
        "_hard_delete_unseen_versions",
        "_finish_reconcile_scan",
    ):
        setattr(worker, method, AsyncMock())
    await worker._reconcile_full_pass()
    worker._ingest_version.assert_not_awaited()
    worker._soft_delete_key.assert_awaited_once_with("ingress", "file")
    worker._hard_delete_unseen_versions.assert_awaited_once_with("start")


async def test_failed_listing_retries_with_a_delay_and_does_not_swallow_cancellation(monkeypatch):
    worker, _ = make_worker()
    worker.s3.list_object_versions.side_effect = [OSError("unavailable"), asyncio.CancelledError()]
    sleep = AsyncMock()
    monkeypatch.setattr(polling.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await polling.poll_versions(worker, 2)
    sleep.assert_awaited_once()
    assert sleep.await_args.args[0] >= 2


async def test_pending_manifest_recovers_after_old_canonical_blob_was_collected():
    import io

    from botocore.exceptions import ClientError

    worker, _ = make_worker()
    worker.domain.blob_bucket = "bucket"
    pending = "pending/openwebui/new/" + "b" * 32

    def read(*, Bucket, Key):
        assert Bucket == "bucket"
        if Key == pending:
            return {"Body": io.BytesIO(b"original")}
        raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")

    worker.s3.get_object.side_effect = read
    assert worker._manifest_bytes("blobs/old", pending)[0] == b"original"
    with pytest.raises(ClientError):
        worker._manifest_bytes("blobs/old", None)
    worker.s3.get_object.side_effect = ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject")
    with pytest.raises(ClientError):
        worker._manifest_bytes("blobs/old", pending)
    assert worker.s3.get_object.call_count == 4
    for bad in ("uploads/private", "pending/openwebui/other/" + "b" * 32, "", 1):
        with pytest.raises(ValueError):
            worker_module._pending_key(bad, "new")
    assert worker_module._pending_key(pending, "new") == pending
    assert worker_module._pending_key(None, "new") is None
