import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.application.use_cases.document.load_document import IndexSource, SourceConflict
from relrag.infrastructure.persistence.postgres.unit_of_work import PostgresUnitOfWork
from relrag.infrastructure.s3_ingestion import reindex_lease
from relrag.infrastructure.s3_ingestion.worker import S3IngestionWorker

NOW = datetime.now(UTC)


class _Transaction:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False


class _Rows:
    def __init__(self, rows):
        self.rows = rows

    async def fetchone(self):
        return self.rows[0] if self.rows else None

    async def fetchall(self):
        return self.rows


class _Connection:
    def __init__(self, pool):
        self.pool = pool

    def transaction(self):
        return _Transaction()

    async def execute(self, statement, params=None):
        normalized = " ".join(statement.split())
        self.pool.statements.append((normalized, params))
        if "RETURNING e.id" in normalized:
            return _Rows([
                (42, "ingress", "trials/study.xlsx", "version-1", "create", False, 1, NOW, "processing", NOW),
                (43, "ingress", "stale.txt", "version-2", "create", False, 8, None, "failed", NOW),
            ])
        return _Rows([])


class _Pool:
    def __init__(self):
        self.statements = []

    @asynccontextmanager
    async def connection(self):
        yield _Connection(self)


def _worker(pool):
    worker = object.__new__(S3IngestionWorker)
    worker.pool = pool
    worker.domain = SimpleNamespace(name="public")
    return worker


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("attempts", "expected_state", "expected_delay"),
    [(1, "pending", 5), (4, "pending", 40), (8, "failed", None)],
)
async def test_failed_event_uses_bounded_exponential_retry(attempts, expected_state, expected_delay):
    pool = _Pool()
    worker = _worker(pool)
    before = datetime.now(UTC)

    claim = reindex_lease.EventClaim(42, NOW)
    await worker._fail_event(claim, attempts, "embedding service temporarily unavailable")

    statement, params = pool.statements[-1]
    assert "next_attempt_at = %s" in statement
    assert params[-2:] == claim and "claimed_at=%s" in statement
    assert "next_attempt_at > clock_timestamp()" in statement
    assert params[0:2] == (expected_state, "embedding service temporarily unavailable")
    if expected_delay is None:
        assert params[2] is None
    else:
        assert expected_delay <= (params[2] - before).total_seconds() <= expected_delay + 1


@pytest.mark.asyncio
async def test_claim_events_waits_for_retry_deadline_and_clears_it_when_claimed():
    pool = _Pool()
    worker = _worker(pool)

    events = await worker._claim_events(limit=10)

    statement, _ = pool.statements[-1]
    assert "FOR UPDATE SKIP LOCKED" in statement
    assert "next_attempt_at IS NULL OR next_attempt_at <= clock_timestamp()" in statement
    assert "WHEN due.exhausted THEN 'failed'" in statement
    assert "AND attempts <" not in statement
    assert events == [
        {
            "id": 42,
            "bucket": "ingress",
            "object_path": "trials/study.xlsx",
            "source_version_id": "version-1",
            "event_type": "create",
            "is_directory": False,
            "attempts": 1,
            "claim": reindex_lease.EventClaim(42, NOW),
            "received_at": NOW,
        }
    ]


async def test_completed_upload_cannot_ack_an_expired_or_reassigned_claim():
    pool = _Pool()
    claim = reindex_lease.EventClaim(41, NOW)
    await _worker(pool)._finish_event(claim)
    sql, args = pool.statements[-1]
    assert args[-2:] == claim
    assert "state='processing'" in sql and "claimed_at=%s" in sql
    assert "next_attempt_at > clock_timestamp()" in sql


@pytest.mark.parametrize("owned", [True, False])
async def test_publication_checks_inbox_lease_inside_the_vector_transaction(owned):
    claim = (42, NOW)
    source = IndexSource(uuid4(), "version", b"digest", ingest_claim=claim)
    db = AsyncMock()
    db.execute.return_value.fetchone.side_effect = [(source.file_id,), (42,) if owned else None]
    uow = object.__new__(PostgresUnitOfWork)
    uow._conn = db
    if owned:
        await uow.publish_extraction(source, uuid4(), uuid4())
    else:
        with pytest.raises(SourceConflict, match="inbox"):
            await uow.publish_extraction(source, uuid4(), uuid4())
    sql, params = db.execute.await_args.args
    assert "UPDATE s3_event_inbox" in sql and params == claim
    assert "claimed_at=%s" in sql and "next_attempt_at > clock_timestamp()" in sql


@pytest.mark.parametrize("owned", [True, False])
async def test_long_upload_renews_until_done_or_lost(monkeypatch, owned):
    monkeypatch.setattr(reindex_lease, "HEARTBEAT_SECONDS", 0.001)
    renewed = asyncio.Event()
    cancelled = asyncio.Event()
    claim = reindex_lease.EventClaim(42, NOW)

    async def work():
        try:
            if owned:
                await renewed.wait()
                return 200
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def execute(sql, args):
        assert "UPDATE s3_event_inbox" in sql and "SET claimed_at" not in sql
        assert args == claim and "next_attempt_at > clock_timestamp()" in sql
        renewed.set()
        return _Rows([(42,)] if owned else [])

    @asynccontextmanager
    async def connection():
        yield SimpleNamespace(execute=execute)

    result = await asyncio.wait_for(
        reindex_lease.while_claimed(SimpleNamespace(connection=connection), claim, work()), 2
    )
    assert result == (200 if owned else None)
    assert renewed.is_set() and cancelled.is_set()


async def test_ownership_reaches_publication_and_replayed_version_is_not_reindexed(monkeypatch):
    from unittest.mock import Mock

    from relrag.infrastructure.s3_ingestion import worker as module

    pool = _Pool()
    worker = _worker(pool)
    worker.domain.dedup_secret = b"test"
    worker.collection_id = uuid4()
    worker.s3 = Mock()
    worker.s3.list_object_versions.return_value = {
        "Versions": [{"Key": "study.txt", "VersionId": "v1", "IsLatest": True}]
    }
    worker._read_object_version = Mock(return_value=(b"test document", "text/plain", {}))
    worker._ensure_canonical_blob = AsyncMock()
    worker._get_logical_file = AsyncMock(side_effect=[None, {"state": "ready", "source_object_deleted": True}])
    worker._cleanup_ingress_version = AsyncMock()
    worker.load_document = AsyncMock()
    worker._hard_delete_missing_versions = AsyncMock()
    worker._restore_s3_soft_deleted_key = AsyncMock()
    monkeypatch.setattr(_Connection, "commit", AsyncMock(), raising=False)
    staged = AsyncMock(return_value=uuid4())
    monkeypatch.setattr(module, "stage", staged)
    claim = reindex_lease.EventClaim(42, NOW)
    event = {
        "is_directory": False, "object_path": "study.txt", "event_type": "create",
        "bucket": "ingress", "source_version_id": "v1", "claim": claim,
    }
    await worker.process_event(event)
    await worker.process_event({**event, "claim": reindex_lease.EventClaim(43, NOW)})
    worker._read_object_version.assert_called_once()
    staged.assert_awaited_once()
    assert staged.await_args.kwargs["claim"] == claim
    worker.load_document.execute.assert_awaited_once()
    assert worker.load_document.execute.await_args.kwargs["source"].ingest_claim == claim
    worker._cleanup_ingress_version.assert_awaited_once_with("ingress", "study.txt", "v1", claim=claim)


async def test_loss_after_extraction_rejects_staging_and_source_cleanup():
    from unittest.mock import Mock

    from relrag.infrastructure.document_parsers.base import ParseResult
    from relrag.infrastructure.s3_ingestion.extraction import stage

    pool = _Pool()
    worker = _worker(pool)
    worker.s3 = Mock()
    claim = reindex_lease.EventClaim(42, NOW)
    with pytest.raises(SourceConflict, match="inbox"):
        await stage(
            _Connection(pool), domain="public", bucket="ingress", key="sample", version="v1",
            ref=None, name="sample", collection=uuid4(), blob="blob", digest=b"digest",
            metadata={}, parsed=ParseResult("text", {}), size=4, mime="text/plain", claim=claim,
        )
    with pytest.raises(SourceConflict, match="inbox"):
        await worker._cleanup_ingress_version("ingress", "sample", "v1", claim=claim)
    worker.s3.delete_object.assert_not_called()
