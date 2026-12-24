import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID

import pytest

from relrag.infrastructure.auth.obo import (
    InvalidOBOAssertion,
    issue_obo_assertion,
    verify_obo_assertion,
)
from relrag.infrastructure.s3_ingestion.protobuf_event import (
    decode_event,
    parse_filer_s3_path,
)
from relrag.infrastructure.s3_ingestion.worker import S3IngestionWorker


def _varint(value: int) -> bytes:
    encoded = bytearray()
    while value > 0x7F:
        encoded.append((value & 0x7F) | 0x80)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def _bytes_field(number: int, value: bytes) -> bytes:
    return _varint((number << 3) | 2) + _varint(len(value)) + value


def _varint_field(number: int, value: int) -> bytes:
    return _varint(number << 3) + _varint(value)


def test_decode_create_notification_and_s3_version_path() -> None:
    entry = _varint_field(2, 0)
    notification = _bytes_field(2, entry)
    path = b"/buckets/relrag-ingress/docs/manual.pdf.versions/v-17"

    expected = (
        path.decode(),
        False,
        "create",
    )
    assert decode_event(notification, path) == expected
    response = _bytes_field(1, path) + _bytes_field(2, notification) + _varint_field(3, 1_800_000_000)
    assert decode_event(response, None) == expected
    assert parse_filer_s3_path(path.decode()) == (
        "relrag-ingress",
        "docs/manual.pdf",
        "v-17",
    )


def test_decode_rejects_notification_without_path() -> None:
    with pytest.raises(ValueError, match="missing its path"):
        decode_event(_bytes_field(2, b""), None)


@pytest.mark.asyncio
async def test_directory_metadata_event_does_not_scan_prefix() -> None:
    worker = object.__new__(S3IngestionWorker)

    await worker.process_event(
        {
            "object_path": "prototype/bench/",
            "event_type": "update",
            "source_version_id": None,
            "is_directory": True,
        }
    )


def test_obo_assertion_verifies_and_rejects_tampering() -> None:
    secret = "test-relrag-obo-secret-that-is-over-32-bytes"
    now = int(time.time())
    token = issue_obo_assertion(
        principal_id="user-123",
        actor="test-adapter",
        issuer="relrag-obo/test",
        secret=secret,
    )
    identity = verify_obo_assertion(
        token,
        secret=secret,
        allowed_issuers={"relrag-obo/test"},
        now=now,
    )
    assert (identity.principal_id, identity.actor, identity.issuer) == (
        "user-123",
        "test-adapter",
        "relrag-obo/test",
    )

    header, payload, signature = token.split(".")
    tampered = f"{header}.{payload}.{'A' if signature[0] != 'A' else 'B'}{signature[1:]}"
    with pytest.raises(InvalidOBOAssertion):
        verify_obo_assertion(tampered, secret=secret, allowed_issuers={"relrag-obo/test"})


def test_obo_assertion_rejects_expired_tokens() -> None:
    now = int(time.time())
    token = issue_obo_assertion(
        principal_id="user-123",
        actor="test-adapter",
        issuer="relrag-obo/test",
        secret="test-relrag-obo-secret-that-is-over-32-bytes",
        ttl_seconds=5,
    )
    with pytest.raises(InvalidOBOAssertion, match="not currently valid"):
        verify_obo_assertion(
            token,
            secret="test-relrag-obo-secret-that-is-over-32-bytes",
            allowed_issuers={"relrag-obo/test"},
            now=now + 6,
        )


class _RowsCursor:
    def __init__(self, rows=()):
        self.rows = rows

    async def fetchall(self):
        return self.rows


class _DeleteOutboxConnection:
    def __init__(self, pool):
        self.pool = pool

    def transaction(self):
        return _Transaction()

    async def execute(self, statement, params=None):
        normalized = " ".join(statement.split())
        self.pool.statements.append((normalized, params))
        if "SELECT id, source_bucket, source_key, source_version_id, external_ref_id" in normalized:
            return _RowsCursor(
                [(1, "relrag-ingress", "smoke/file.txt", "version-1", "owui-file-123")]
            )
        return _RowsCursor()


class _DeleteOutboxPool:
    def __init__(self):
        self.statements = []

    @asynccontextmanager
    async def connection(self):
        yield _DeleteOutboxConnection(self)


class _SourceS3:
    def __init__(self):
        self.deleted = []

    def delete_object(self, **kwargs):
        self.deleted.append(kwargs)


class _Transaction:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False


@pytest.mark.asyncio
async def test_source_delete_outbox_removes_hard_delete_tombstone():
    pool = _DeleteOutboxPool()
    s3 = _SourceS3()
    worker = object.__new__(S3IngestionWorker)
    worker.pool = pool
    worker.s3 = s3
    worker.domain = SimpleNamespace(
        name="public",
        collection_id=UUID("19f6144c-8113-46e6-9521-605e5c888769"),
    )
    worker.collection_id = worker.domain.collection_id

    await worker._process_source_delete_outbox()

    assert s3.deleted == [
        {"Bucket": "relrag-ingress", "Key": "smoke/file.txt", "VersionId": "version-1"}
    ]
    assert any(
        "DELETE FROM s3_external_file_tombstone" in statement
        and params[0] == "owui-file-123"
        for statement, params in pool.statements
    )
