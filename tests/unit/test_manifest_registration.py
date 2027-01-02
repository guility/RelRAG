"""The KB and its owner must exist even if the parser never produces text."""

import asyncio
import hashlib
import hmac
import io
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from tests.unit.test_s3_ingest_locks import Pool

from relrag.infrastructure.s3_ingestion import registration


def make_upload():
    secret = b"test"
    identity = str(uuid4())
    key = f"__relrag_refs/openwebui/{identity}.json"
    digest = hashlib.sha256(b"unparseable").digest()
    blob = "blobs/" + hmac.digest(secret, digest, "sha256").hex()
    manifest = {
        "version": 1,
        "external_ref_id": identity,
        "sha256": digest.hex(),
        "filename": "unsupported.bin",
        "blob_key": blob,
        "metadata": {
            "OpenWebUI-File-Id": identity,
            "OpenWebUI-User-Id": "uploader",
            "OpenWebUI-Knowledge-Id": "base",
        },
    }
    worker = SimpleNamespace(
        domain=SimpleNamespace(name="public", ingress_bucket="ingress", dedup_secret=secret),
        collection_id=uuid4(),
        pool=Pool(),
        s3=Mock(),
        _canonical_blob_matches=Mock(return_value=True),
        load_document=AsyncMock(),
    )
    worker.s3.get_object.side_effect = lambda **kw: {
        "VersionId": "version",
        "Metadata": {"relrag-manifest": "1"},
        "Body": io.BytesIO(json.dumps(manifest).encode()),
    }
    return worker, manifest, key


@pytest.fixture
def upload():
    return make_upload()


@pytest.mark.parametrize("state", ["failed", "pending", "processing"])
async def test_register_before_parse_keeps_reference_and_never_claims_event(upload, state):
    worker, manifest, key = upload
    await registration.register(worker, key, "version", state)
    worker.s3.get_object.assert_called_once_with(Bucket="ingress", Key=key)
    worker._canonical_blob_matches.assert_called_once_with(manifest["blob_key"], manifest["sha256"])
    worker.load_document.execute.assert_not_called()
    calls = worker.pool.calls
    assert "pg_advisory_xact_lock" in calls[0][0]
    sql, params = next(call for call in calls if "INSERT INTO logical_file" in call[0])
    assert "ON CONFLICT DO NOTHING" in sql and "s3_external_file_tombstone" in sql
    assert manifest["external_ref_id"] in params and key in params and "version" in params
    assert ("failed" if state == "failed" else "pending") in params
    assert next(arg.obj for arg in params if hasattr(arg, "obj")) == manifest["metadata"]
    assert not any("UPDATE s3_event_inbox" in s for s, _ in calls)


@pytest.mark.parametrize(
    "fault", ["hash", "blob", "version", "owner", "multiple", "identity", "missing", "oversize"]
)
async def test_never_forge_a_membership_or_resurrect_old_uploads(upload, fault):
    worker, manifest, key = upload
    if fault == "hash":
        manifest["sha256"] = "00" * 32
    if fault == "blob":
        manifest["blob_key"] = "blobs/not-the-object"
    if fault == "owner":
        del manifest["metadata"]["OpenWebUI-User-Id"]
    if fault == "multiple":
        manifest["metadata"]["OpenWebUI-Knowledge-Ids"] = ["other"]
    if fault == "identity":
        manifest["external_ref_id"] = str(uuid4())
    if fault == "missing":
        worker._canonical_blob_matches.return_value = False
    if fault == "oversize":
        manifest["filename"] = "a" * 70000
    await registration.register(worker, key, "old" if fault == "version" else "version", "failed")
    assert not any("INSERT INTO" in s for s, _ in worker.pool.calls)


async def test_scan_advances_past_bad_uploads_without_blocking_next_file(upload, monkeypatch):
    worker, _, key = upload
    cursor = SimpleNamespace(
        fetchall=AsyncMock(
            return_value=[
                (9, key, "bad", "failed"),
                (11, key, "version", "pending"),
            ]
        )
    )
    worker.pool.execute = AsyncMock(return_value=cursor)
    register = AsyncMock(side_effect=[ValueError("invalid"), None])
    monkeypatch.setattr(registration, "register", register)
    assert await registration.scan(worker, 7) == 11
    assert register.await_count == 2
    query, params = worker.pool.execute.await_args.args
    assert "s3_event_inbox" in query and "logical_file" in query
    assert params == ("public", "ingress", 7)
    cursor.fetchall.return_value = []
    assert await registration.scan(worker, 11) == 0


@pytest.mark.parametrize("fault", ["metadata", "schema", "wrong-key", "wrong-id", "bad-hex"])
async def test_invalid_manifest_is_not_registered(upload, fault):
    worker, manifest, key = upload
    response = worker.s3.get_object()
    if fault == "metadata":
        response["Metadata"] = {}
        worker.s3.get_object.side_effect = None
        worker.s3.get_object.return_value = response
    elif fault == "schema":
        manifest["version"] = 2
    elif fault == "wrong-key":
        manifest["external_ref_id"] = str(uuid4())
    elif fault == "wrong-id":
        manifest["metadata"]["OpenWebUI-File-Id"] = str(uuid4())
    else:
        manifest["sha256"] = "not-hex"
    await registration.register(worker, key, "version", "pending")
    worker._canonical_blob_matches.assert_not_called()
    assert not worker.pool.calls


async def test_registration_yields_after_a_sweep_and_recovers_from_database_outage(
    upload, monkeypatch
):
    worker, _, _ = upload
    scan = AsyncMock(side_effect=[11, 0, RuntimeError("transient")])
    sleep = AsyncMock(side_effect=[None, asyncio.CancelledError()])
    monkeypatch.setattr(registration, "scan", scan)
    monkeypatch.setattr(registration.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await registration.register_manifests(worker)
    assert [args.args[1] for args in scan.await_args_list] == [0, 11, 0]
    assert sleep.await_count == 2
