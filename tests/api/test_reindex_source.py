"""Digest-only refreshes must never trust a path or receive arbitrary document bytes."""

import asyncio
import hmac
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from botocore.exceptions import ClientError
from tests.api import test_reindex_file

from relrag.infrastructure.s3_ingestion.reindex import process_refresh
from relrag.infrastructure.s3_ingestion.worker import WORKER_SUBJECT, S3IngestionWorker

api = test_reindex_file.api


@pytest.mark.parametrize("current", [True, False, None])
def test_incremental_requires_a_matching_index_receipt(api, current):
    api.body.pop("content_base64")
    answers = [api.row, (current, None)]
    if not current:
        answers.extend([(1,), (200,), (True, None)])
    api.conn.execute.return_value.fetchone.side_effect = answers
    response = api.submit(content_sha256=api.digest.hex(), mode="incremental")
    assert response.status_code == 200
    assert response.json["unchanged"] is bool(current)
    assert api.conn.execute.await_count == len(answers) + 1
    sql, _ = api.conn.execute.await_args_list[2].args
    assert "index_fingerprint" in sql and "source_location" in sql
    assert "vector_send" in sql and "chunk_overlap" in sql and "sha256(lf.preview)" in sql


def test_incremental_rechecks_published_profile_before_reporting_success(api):
    api.body.pop("content_base64")
    api.conn.execute.return_value.fetchone.side_effect = [
        api.row,
        (False, None),
        (1,),
        (200,),
        (False, None),
    ]
    assert api.submit(content_sha256=api.digest.hex(), mode="incremental").status_code == 409


def test_incremental_rejects_stale_or_unsupported_request(api):
    assert api.submit(mode="incremental").status_code == 400
    api.body.pop("content_base64")
    assert api.submit(content_sha256=api.digest.hex(), mode="typo").status_code == 400
    assert api.submit(content_sha256="0" * 64, mode="incremental").status_code == 409
    api.conn.execute.assert_awaited_once()


def test_refresh_by_digest_reuses_signed_identity(api):
    api.body.pop("content_base64")
    api.conn.execute.return_value.fetchone.side_effect = [api.row, (1,), (200,)]
    response = api.submit(content_sha256=api.digest.hex())
    assert response.status_code == 200
    assert response.json == {
        "status": "ready",
        "document_id": str(api.doc),
        "file_id": api.file,
        "knowledge_id": api.knowledge,
    }
    assert api.conn.execute.await_count == 3
    sql, args = api.conn.execute.await_args_list[1].args
    assert "ON CONFLICT" in sql and "RETURNING id" in sql
    assert api.knowledge in args and api.logical_file in args and api.digest in args
    assert api.data not in args
    api.loader.execute.assert_not_called()


def test_signed_scope_still_required(api):
    api.body.pop("content_base64")
    assert (
        api.submit(auth=api.headers(scope=None), content_sha256=api.digest.hex()).status_code == 403
    )
    assert api.submit(knowledge_id="another", content_sha256=api.digest.hex()).status_code == 403
    api.permissions.resolve_search_scope.return_value = []
    assert api.submit(content_sha256=api.digest.hex()).status_code == 403
    api.conn.execute.assert_not_called()


def test_unknown_source_or_mismatched_digest_never_queued(api):
    assert api.submit(content_sha256=api.digest.hex()).status_code == 400
    api.body.pop("content_base64")
    assert api.submit(content_sha256=api.digest.hex(), key="blobs/elsewhere").status_code == 400
    assert api.submit(content_sha256="not-hex").status_code == 400
    assert api.submit(content_sha256="00" * 32).status_code == 409
    assert api.conn.execute.await_count == 1
    api.conn.execute.return_value.fetchone.return_value = (*api.row[:7], "bogus", api.row[8])
    assert api.submit(content_sha256=api.digest.hex()).status_code == 409
    assert api.conn.execute.await_count == 2
    api.loader.execute.assert_not_called()


@pytest.mark.parametrize("status", [403, 404, 409, 413, 422, 502, 503, 504])
def test_queue_result_preserves_error_status(api, status):
    api.body.pop("content_base64")
    api.conn.execute.return_value.fetchone.side_effect = [api.row, (1,), (status,)]
    assert api.submit(content_sha256=api.digest.hex()).status_code == status
    api.loader.execute.assert_not_called()


def test_queue_does_not_poll_if_version_changed(api):
    api.body.pop("content_base64")
    api.conn.execute.return_value.fetchone.side_effect = [api.row, None]
    assert api.submit(content_sha256=api.digest.hex()).status_code == 409


def test_queue_propagates_timeout(api):
    api.body.pop("content_base64")
    api.conn.execute.return_value.fetchone.side_effect = [api.row, (1,), TimeoutError()]
    assert api.submit(content_sha256=api.digest.hex()).status_code == 504


@pytest.fixture
def worker(api):
    worker = object.__new__(S3IngestionWorker)
    key = b"test-domain"
    worker.domain = SimpleNamespace(name="public", dedup_secret=key, blob_bucket="canonical")
    worker.collection_id = api.collection
    worker.load_document = api.loader
    worker.s3 = Mock()
    worker.active = False

    @asynccontextmanager
    async def connection():
        assert not worker.active
        worker.active = True
        try:
            yield api.conn
        finally:
            worker.active = False

    def read(size):
        assert not worker.active
        return api.data

    async def publish(*args, **kwargs):
        assert not worker.active
        return SimpleNamespace(id=api.doc)

    worker.pool = SimpleNamespace(connection=connection)
    api.loader.execute.side_effect = publish
    worker.stream = Mock(read=Mock(side_effect=read))
    worker.s3.get_object.return_value = {"Body": worker.stream, "ContentLength": len(api.data)}
    digest = hmac.digest(key, api.digest, "sha256")
    worker.blob = "blobs/" + digest.hex()
    worker.row = (*api.row[:6], digest, worker.blob, api.row[8])
    worker.job = (
        42,
        9,
        api.knowledge,
        api.file,
        api.logical_file,
        "version-1",
        api.digest,
        api.doc,
        1,
    )
    api.conn.execute.return_value.fetchone.side_effect = [worker.job, worker.row]
    return worker


async def test_claim_uses_canonical_key_without_holding_connection(api, worker):
    assert await process_refresh(worker, WORKER_SUBJECT)
    sql, params = api.conn.execute.await_args_list[0].args
    assert "FOR UPDATE SKIP LOCKED" in sql and params == ("public", api.collection)
    worker.s3.get_object.assert_called_once_with(Bucket="canonical", Key=worker.blob)
    worker.stream.close.assert_called_once()
    args, kw = api.loader.execute.await_args
    assert args[0] == WORKER_SUBJECT and args[1].content == api.data.decode()
    assert kw["reindex"] and kw["source"].digest == api.digest
    assert kw["source"].knowledge_id == api.knowledge and kw["source"].version == "version-1"
    assert "lease_until" in sql and "interval '60 seconds'" in sql
    assert "attempts=attempts+1" in sql and "status IS NULL" in sql
    assert kw["source"].reindex_claim == (42, 9)
    # Success is written by the loader, atomically with publishing the index.
    assert not any("SET status" in c.args[0] for c in api.conn.execute.await_args_list)


@pytest.mark.parametrize(
    "reason",
    [
        "expired",
        "missing",
        "wrong_domain",
        "corrupt",
        "too_large",
        "timeout",
        "not_found",
        "offline",
    ],
)
async def test_never_publish_changed_or_unavailable_source(api, worker, reason):
    status = 409
    if reason == "expired":
        changed = (*worker.row[:2], "new-version", *worker.row[3:])
        api.conn.execute.return_value.fetchone.side_effect = [worker.job, changed]
    elif reason == "missing":
        api.conn.execute.return_value.fetchone.side_effect = [worker.job, None]
    elif reason == "wrong_domain":
        worker.domain.dedup_secret = b"another-domain"
    elif reason == "corrupt":
        worker.stream.read.side_effect = lambda size: b"changed"
    elif reason == "too_large":
        worker.s3.get_object.return_value["ContentLength"] = 2**40
        status = 413
    elif reason == "timeout":
        worker.stream.read.side_effect = TimeoutError()
        status = 504
    else:
        code = "NoSuchKey" if reason == "not_found" else "InternalError"
        worker.s3.get_object.side_effect = ClientError({"Error": {"Code": code}}, "GetObject")
        status = 404 if reason == "not_found" else 502
    await process_refresh(worker, WORKER_SUBJECT)
    api.loader.execute.assert_not_called()
    if reason in ("expired", "missing", "wrong_domain"):
        worker.s3.get_object.assert_not_called()
    elif reason in ("too_large", "corrupt", "timeout"):
        worker.stream.close.assert_called_once()
    sql, args = api.conn.execute.await_args_list[-2].args
    assert args == (status, 42, 9)
    assert "claimed_at=%s" in sql and "lease_until > clock_timestamp()" in sql


async def test_no_job(api, worker):
    api.conn.execute.return_value.fetchone.side_effect = [None]
    await process_refresh(worker, WORKER_SUBJECT)
    assert api.conn.execute.await_count == 1
    worker.s3.get_object.assert_not_called()


async def test_busy_refresh_does_not_block_uploads(worker, monkeypatch):
    from relrag.infrastructure.s3_ingestion import worker as worker_module

    busy = asyncio.Event()
    uploaded = asyncio.Event()
    worker._verify_buckets = Mock()
    worker._ensure_worker_permission = AsyncMock()

    async def hold_until_cancelled(*args):
        busy.set()
        await asyncio.Event().wait()

    async def accept_uploads():
        await busy.wait()
        uploaded.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(worker_module, "process_refresh", hold_until_cancelled)
    monkeypatch.setattr(worker, "_consume_events", accept_uploads)
    main = asyncio.create_task(worker.run())
    try:
        await asyncio.wait_for(uploaded.wait(), timeout=2)
    finally:
        main.cancel()
        with pytest.raises(asyncio.CancelledError):
            await main
    worker._ensure_worker_permission.assert_awaited_once()


async def test_cancelled_worker_leaves_job_for_the_next_lease(api, worker):
    started = asyncio.Event()

    async def interrupted(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    api.loader.execute.side_effect = interrupted
    task = asyncio.create_task(process_refresh(worker, WORKER_SUBJECT))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert api.conn.execute.await_count == 2
    assert not worker.active

    # PostgreSQL hands out the expired row to a new worker with a new token.
    second = (42, 10, *worker.job[2:-1], 2)
    api.conn.execute.return_value.fetchone.side_effect = [second, worker.row]
    api.loader.execute.side_effect = None
    await process_refresh(worker, WORKER_SUBJECT)
    assert api.loader.execute.await_args.kwargs["source"].reindex_claim == (42, 10)
    assert "lease_until <= clock_timestamp()" in api.conn.execute.await_args_list[2].args[0]


async def test_poison_job_stops_after_three_abandoned_claims(api, worker):
    api.conn.execute.return_value.fetchone.side_effect = [(*worker.job[:-1], 4)]
    await process_refresh(worker, WORKER_SUBJECT)
    worker.s3.get_object.assert_not_called()
    api.loader.execute.assert_not_called()
    assert any(
        c.args[1] == (504, 42, 9) for c in api.conn.execute.await_args_list if len(c.args) > 1
    )


@pytest.mark.parametrize("renewed", [True, False, "timeout"])
async def test_watchdog_renews_only_a_live_claim_or_stops_work(api, worker, monkeypatch, renewed):
    from relrag.infrastructure.s3_ingestion import reindex_lease

    monkeypatch.setattr(reindex_lease, "HEARTBEAT_SECONDS", 0.01)
    seen = asyncio.Event()
    stopped = asyncio.Event()

    async def publish():
        try:
            assert not worker.active
            if renewed is True:
                await seen.wait()
                return 200
            else:
                await asyncio.Event().wait()
        finally:
            stopped.set()

    async def execute(sql, params=None):
        if "SET lease_until" in sql:
            assert "claimed_at=%s" in sql and params == (42, 9)
            assert "status IS NULL" in sql and "lease_until > clock_timestamp()" in sql
            assert "interval '60 seconds'" in sql and "SET claimed_at" not in sql
            seen.set()
            if renewed == "timeout":
                raise TimeoutError
            return SimpleNamespace(fetchone=AsyncMock(return_value=(42,) if renewed else None))
        return api.conn.execute.return_value

    api.conn.execute.side_effect = execute
    job = reindex_lease.Claim(*worker.job)
    status = await asyncio.wait_for(
        reindex_lease.while_claimed(worker.pool, job, publish()), timeout=2
    )
    assert status == (200 if renewed is True else None)
    assert stopped.is_set() and seen.is_set() and not worker.active
    assert not any("SET status" in c.args[0] for c in api.conn.execute.await_args_list)


async def test_embedding_failure_is_terminal_for_this_request(api, worker):
    from relrag.infrastructure.embedding.openai_provider import EmbeddingsUnavailable

    api.loader.execute.side_effect = EmbeddingsUnavailable("unavailable")
    await process_refresh(worker, WORKER_SUBJECT)
    api.loader.execute.assert_awaited_once()
    sql, args = api.conn.execute.await_args_list[-2].args
    assert "SET status=%s" in sql and args == (503, 42, 9)


@pytest.mark.parametrize(
    "mode,current,same,enqueue,unchanged",
    [
        ("full", True, True, False, None),
        ("full", True, False, True, None),
        ("full", False, True, True, None),
        ("incremental", True, True, False, False),
        ("incremental", True, False, False, True),
        ("incremental", False, True, True, False),
    ],
)
def test_resume_operation_checks_identity_and_profile(api, mode, current, same, enqueue, unchanged):
    api.body.pop("content_base64")
    op = uuid4()
    rows = [api.row, (current, op if same else uuid4())]
    if enqueue:
        rows.extend([(1,), (200,), (True, op)])
    api.conn.execute.return_value.fetchone.side_effect = rows
    response = api.submit(content_sha256=api.digest.hex(), mode=mode, operation_id=str(op))
    assert response.status_code == 200
    assert response.json.get("unchanged") is unchanged
    assert api.conn.execute.await_count == len(rows) + 1
    assert "index_operation_id" in api.conn.execute.await_args_list[2].args[0]
    if enqueue:
        sql, params = api.conn.execute.await_args_list[3].args
        assert "operation_id" in sql and op in params
        assert "s3_reindex_job.operation_id=EXCLUDED.operation_id" in sql


@pytest.mark.parametrize("mode", ["incremental", "full"])
@pytest.mark.parametrize("mismatch", ["profile", "operation"])
def test_operation_rechecks_published_receipt(api, mode, mismatch):
    api.body.pop("content_base64")
    op = uuid4()
    receipt = (mismatch != "profile", uuid4() if mismatch == "operation" else op)
    api.conn.execute.return_value.fetchone.side_effect = [api.row, None, (1,), (200,), receipt]
    response = api.submit(content_sha256=api.digest.hex(), mode=mode, operation_id=str(op))
    assert response.status_code == 409


def test_operation_id_requires_valid_uuid_and_digest(api):
    assert api.submit(operation_id=str(uuid4())).status_code == 400
    api.body.pop("content_base64")
    assert api.submit(content_sha256=api.digest.hex(), operation_id="invalid").status_code == 400
    api.conn.execute.assert_not_called()


async def test_replay_check_and_enqueue_share_lock_but_wait_does_not(api):
    from relrag.infrastructure.s3_ingestion.reindex import Original, enqueue_refresh

    op = uuid4()
    transactions = []

    @asynccontextmanager
    async def connection():
        conn = AsyncMock()
        transactions.append(conn)
        conn.execute.return_value.fetchone.side_effect = {
            1: [(False, None), (1,)],
            2: [(200,)],
            3: [(True, op)],
        }[len(transactions)]
        yield conn

    await enqueue_refresh(
        SimpleNamespace(connection=connection),
        api.collection,
        api.knowledge,
        api.file,
        Original(*api.row),
        op,
    )
    first, polling, verify = transactions
    lock, receipt, insert = first.execute.await_args_list
    assert "FOR UPDATE" in lock.args[0] and api.logical_file in lock.args[1]
    assert "index_fingerprint" in receipt.args[0]
    assert "INSERT INTO s3_reindex_job" in insert.args[0]
    assert "SELECT status" in polling.execute.await_args.args[0]
    assert "index_fingerprint" in verify.execute.await_args.args[0]
