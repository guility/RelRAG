"""Real ASGI + PostgreSQL + S3 control points for C02, C03 and C11."""

import asyncio
import os
import runpy
import secrets
from typing import Any
from uuid import uuid4

import httpx
import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from falcon.testing import ASGIConductor
from psycopg import AsyncConnection
from psycopg.conninfo import make_conninfo
from sqlalchemy import create_engine, pool
from tests.compatible.client import Actor, metadata, uid
from tests.compatible.lifecycle import duplicate_subject
from tests.compatible.pressure import HoldResponse, revoke_during_range

from relrag.config import get_settings
from relrag.infrastructure.auth.obo import issue_obo_assertion
from relrag.infrastructure.knowledge.objects import Originals
from relrag.infrastructure.knowledge.runtime import configured_domain
from relrag.main import create_relrag_app

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        os.getenv("RELRAG_TEST_KNOWLEDGE") != "1",
        reason="requires isolated S3 buckets and PostgreSQL",
    ),
]


@pytest.fixture
async def isolated_api(monkeypatch):
    """Only the disposable schema is visible to this app. No worker consumes it."""
    settings = get_settings()
    assert settings.embedding_provider == "hashing" and not settings.vision_model
    assert settings.environment == "development"
    namespace = "test_transfer_" + uuid4().hex
    engine = create_engine(
        settings.database_url.replace("postgresql://", "postgresql+psycopg://"),
        poolclass=pool.NullPool,
    )
    secret = secrets.token_urlsafe(48)
    monkeypatch.setenv("RELRAG_COMPATIBLE_API", "true")
    monkeypatch.setenv("RELRAG_OBO_HMAC_SECRET", secret)
    monkeypatch.setenv("RELRAG_REQUIRE_PASSTHROUGH", "true")
    monkeypatch.setenv("RELRAG_OBO_ISSUERS", "relrag-obo/open-webui")
    for key in ("DATABASE_URL", "RELRAG_READER_DATABASE_URL"):
        original = os.environ.get(key) or settings.database_url
        monkeypatch.setenv(
            key, make_conninfo(original, options=f"-csearch_path={namespace},public")
        )
    domain = configured_domain()
    assert domain is not None
    objects = Originals(domain)
    with engine.begin() as conn:
        conn.exec_driver_sql(f"CREATE SCHEMA {namespace}")
        conn.exec_driver_sql(f"SET LOCAL search_path = {namespace},public")
        with Operations.context(MigrationContext.configure(conn)):
            runpy.run_path("alembic/versions/022_knowledge_catalogue.py")["upgrade"]()
            runpy.run_path("alembic/versions/023_read_epochs.py")["upgrade"]()
            runpy.run_path("alembic/versions/024_knowledge_indexes.py")["upgrade"]()

    def actor(client, subject):
        def headers():
            assertion = issue_obo_assertion(
                principal_id=subject,
                actor="open-webui",
                issuer="relrag-obo/open-webui",
                secret=secret,
            )
            return {"Authorization": "Bearer relrag-obo-required", "X-RelRAG-OBO": assertion}

        return Actor(client, subject, headers)

    get_settings.cache_clear()
    try:
        yield actor
    finally:
        get_settings.cache_clear()
        with engine.begin() as conn:
            keys = list(
                conn.exec_driver_sql(f"SELECT object_key FROM {namespace}.kb_objects").scalars()
            )
            conn.exec_driver_sql(f"DROP SCHEMA {namespace} CASCADE")
        engine.dispose()
        for key in keys:
            await objects.delete(key)


def client_for(app: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url="http://local.test/v1/", transport=httpx.ASGITransport(app=app)
    )


async def test_policy_fences_range_until_complete_or_cancelled(isolated_api):
    app = create_relrag_app()
    original = b" \r\n" * 116000  # Larger than one transport chunk.
    async with ASGIConductor(app), client_for(app) as client:
        owner = isolated_api(client, uid())
        kb = await owner.create("Range pressure")
        await duplicate_subject(owner, kb)
        op = await owner.upload(kb, original)
        for middle, cancel in ((False, False), (True, True)):
            gate = HoldResponse(app, after_first_chunk=middle)
            async with client_for(gate) as delegated:
                reader = isolated_api(delegated, uid())
                await revoke_during_range(owner, reader, kb, op, gate, original, cancel=cancel)
                if cancel:
                    assert 0 < gate.bytes_sent < len(original) - 1
                else:
                    assert gate.bytes_sent == len(original) - 1


async def test_viewer_cannot_fence_other_reads(isolated_api):
    app = create_relrag_app()
    gate = HoldResponse(app)
    async with ASGIConductor(app), client_for(app) as client, client_for(gate) as delegated:
        owner = isolated_api(client, uid())
        viewer = isolated_api(delegated, uid())
        kb = await owner.create("Unauthorized writer")
        await owner.grant(kb, (viewer, "viewer"))
        op = await owner.upload(kb, b"TRANSFER")
        policy = kb.path + "/permissions"
        etag = (await owner.request("GET", policy)).headers["etag"]
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            transfer = group.create_task(viewer.request("GET", kb.version(op) + "/original"))
            try:
                await gate.entered.wait()
                async with asyncio.timeout(2):
                    await viewer.request(
                        "PUT",
                        policy,
                        403,
                        headers={"If-Match": etag},
                        json={"grants": {viewer.subject: "admin"}},
                    )
                    assert (await owner.request("GET", policy)).headers["etag"] == etag
            finally:
                gate.release.set()
        assert transfer.result().content == b"TRANSFER"


async def test_catalogue_fenced_through_last_send(isolated_api):
    app = create_relrag_app()
    gate = HoldResponse(app, path="/knowledge-bases")
    async with ASGIConductor(app), client_for(app) as client, client_for(gate) as delegated:
        owner = isolated_api(client, uid())
        viewer = isolated_api(delegated, uid())
        kb = await owner.create("Protected title")
        await owner.grant(kb, (viewer, "viewer"))
        policy = kb.path + "/permissions"
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            transfer = group.create_task(viewer.items("knowledge-bases"))
            try:
                await gate.entered.wait()
                revoke = group.create_task(owner.grant(kb))
                while (await owner.request("GET", policy, (200, 503))).status_code == 200:
                    assert not revoke.done(), "revoke acknowledged before title transfer"
                    await asyncio.sleep(0.02)
                assert not revoke.done()
            finally:
                gate.release.set()
        assert transfer.result()[0]["knowledge_id"] == kb.id
        assert not await viewer.items("knowledge-bases")


async def test_stalled_download_leaves_capacity_for_queue_and_acl(isolated_api, monkeypatch):
    monkeypatch.setenv("RELRAG_KB_DOWNLOADS", "1")
    app = create_relrag_app()
    gate = HoldResponse(app)
    subject = uid()
    async with ASGIConductor(app), client_for(app) as client, client_for(gate) as slow:
        owner = isolated_api(client, subject)
        kb = await owner.create("Separate download capacity")
        op = await owner.upload(kb, b"ONE")
        path = kb.version(op) + "/original"
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            transfer = group.create_task(isolated_api(slow, subject).request("GET", path))
            try:
                await gate.entered.wait()
                async with asyncio.timeout(2):
                    await owner.request("GET", path, 429, headers={"Range": "bytes=0-0"})
                    assert (await owner.get(kb.operation(op)))["state"] == "accepted"
                    assert (await owner.get(kb.path + "/permissions"))["grants"] == {
                        subject: "admin"
                    }
                    assert not (await owner.search(kb, "ONE"))["results"]
            finally:
                gate.release.set()
        assert transfer.result().content == b"ONE"
        assert (await owner.request("GET", path)).content == b"ONE"


async def test_interrupted_revoke_survives_app_restart(isolated_api):
    app = create_relrag_app()
    gate = HoldResponse(app)
    subject, viewer_id = uid(), uid()
    async with ASGIConductor(app), client_for(app) as client, client_for(gate) as slow:
        owner = isolated_api(client, subject)
        viewer = isolated_api(slow, viewer_id)
        kb = await owner.create("Interrupted writer")
        await owner.grant(kb, (viewer, "viewer"))
        op = await owner.upload(kb, b"IN FLIGHT")
        path = kb.version(op) + "/original"
        policy = kb.path + "/permissions"
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            transfer = group.create_task(viewer.request("GET", path))
            try:
                await gate.entered.wait()
                revoke = group.create_task(owner.grant(kb))
                while (await owner.request("GET", policy, (200, 503))).status_code == 200:
                    assert not revoke.done()
                    await asyncio.sleep(0.02)
                revoke.cancel()
                await asyncio.gather(revoke, return_exceptions=True)
                assert revoke.cancelled()
                await owner.request("GET", policy, 503)
                await owner.request("GET", "knowledge-bases", 503)
                await viewer.request("GET", kb.path, (403, 404, 503))
            finally:
                gate.release.set()
        assert transfer.result().content == b"IN FLIGHT"

    recovered = create_relrag_app()
    async with ASGIConductor(recovered), client_for(recovered) as client:
        owner = isolated_api(client, subject)
        async with asyncio.timeout(5):
            while (await owner.request("GET", policy, (200, 503))).status_code == 503:
                await asyncio.sleep(0.02)
        assert (await owner.get(policy))["grants"] == {subject: "admin"}
        await isolated_api(client, viewer_id).request("GET", path, (403, 404))


async def test_pressure_replay_after_app_restart(isolated_api, monkeypatch):
    subject, key, op_id = uid(), uid(), uid()
    first, next_data = b"PREVIOUS", b"SUBSEQUENT"
    meta = metadata(next_data)
    name = "Same name"
    monkeypatch.setenv("RELRAG_KB_QUEUE_LIMIT", "1")
    app = create_relrag_app()
    async with ASGIConductor(app), client_for(app) as client:
        owner = isolated_api(client, subject)
        await owner.create(name)
        kb = await owner.create(name, key=key)
        accepted = await owner.upload(kb, first)
        await owner.upload(kb, next_data, meta, op_id=op_id, expected=429)
        assert (await owner.get(kb.operation(accepted)))["state"] == "accepted"
        assert not (await owner.search(kb, first.decode()))["results"]
        assert (await owner.request("GET", kb.version(accepted) + "/original")).content == first
        # Reproduce a worker scheduling a retry after a temporary storage fault.
        async with await AsyncConnection.connect(os.environ["DATABASE_URL"]) as control:
            await control.execute(
                """UPDATE kb_jobs SET state='processing', attempt=1,
                       next_attempt_at=clock_timestamp()+interval '1 minute', error=%s
                   WHERE version_id=%s""",
                ("sensitive diagnostic", accepted["version_id"]),
            )

    monkeypatch.setenv("RELRAG_KB_QUEUE_LIMIT", "2")
    app = create_relrag_app()
    async with ASGIConductor(app), client_for(app) as client:
        owner = isolated_api(client, subject)
        assert kb == await owner.create(name, key=key, expected=200)
        assert len(await owner.items("knowledge-bases")) == 2
        waiting = await owner.get(kb.operation(accepted))
        progress = (await owner.get(kb.file(accepted)))["progress"]
        assert waiting["stage"] == progress["stage"] == "processing"
        assert waiting["attempt"] == progress["attempt"] == 1
        assert waiting["next_attempt_at"] == progress["next_attempt_at"]
        assert waiting["error"] == progress["error"] and waiting["error"]["code"]
        assert "sensitive diagnostic" not in str(waiting)
        assert waiting["original_available"] and not waiting["searchable"]
        op = await owner.upload(kb, next_data, meta, op_id=op_id)
        same = await owner.upload(kb, next_data, meta, op_id=op_id, expected=200)
        assert op["version_id"] == same["version_id"]
        assert len(await owner.items(kb.path + "/files")) == 2


@pytest.mark.parametrize("restore", [False, True], ids=["superseded", "withdrawn"])
async def test_stale_replacement_cannot_publish_over_new_binding(isolated_api, restore):
    app = create_relrag_app()
    subject, key = uid(), uid()
    started, release = asyncio.Event(), asyncio.Event()
    data = b"C05 delayed body"

    async def hold_body(scope, receive, send):
        async def delayed():
            part = await receive()
            if data in part.get("body", b""):
                started.set()
                await release.wait()
            return part

        await app(scope, delayed, send)

    async with ASGIConductor(app), client_for(app) as client, client_for(hold_body) as delayed:
        owner = isolated_api(client, subject)
        pending = isolated_api(delayed, subject)
        kb = await owner.create("Concurrent replacement")
        initial = metadata(b"V1")
        old = await owner.upload(kb, b"V1", initial)
        member = await owner.get(kb.file(old))
        source = initial["external_id"]
        meta = metadata(data, external_id=source, version="2", previous=member)
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            group.create_task(pending.upload(kb, data, meta, op_id=key, expected=409))
            try:
                await started.wait()
                status = await owner.get(f"{kb.path}/operations/{key}")
                assert status["state"] == "receiving" and not status["original_available"]
                await owner.upload(kb, data, meta, op_id=key, expected=409)
                if restore:
                    deleted = await owner.detach(kb, member)
                    current = (
                        await owner.request(
                            "POST",
                            kb.file(old) + "/restore",
                            headers={"Idempotency-Key": uid()},
                            json={"deletion_id": deleted["deletion_id"]},
                        )
                    ).json()
                    assert current["version_id"] == old["version_id"]
                    assert current["etag"] != member["etag"]
                else:
                    third = metadata(b"V3", external_id=source, version="3", previous=member)
                    current = await owner.upload(kb, b"V3", third)
            finally:
                release.set()
        replay = await owner.upload(kb, b"V1", initial, expected=200)
        assert replay["state"] == ("withdrawn" if restore else "superseded")
        assert not replay["original_available"] and not replay["searchable"]
        assert "version_id" not in replay
        assert (await owner.get(kb.file(old)))["version_id"] == current["version_id"]


async def test_occupied_intent_and_catalogue_locks_are_retryable(isolated_api):
    app = create_relrag_app()
    async with ASGIConductor(app), client_for(app) as client:
        owner = isolated_api(client, uid())
        kb = await owner.create("Concurrent writes")
        policy = kb.path + "/permissions"
        tag = (await owner.request("GET", policy)).headers["etag"]
        async with await AsyncConnection.connect(os.environ["DATABASE_URL"]) as control:
            # Simulate the first writer holding intent, before it commits its change.
            await control.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 1))", (kb.id,))
            await owner.request(
                "PUT",
                policy,
                503,
                headers={"If-Match": tag},
                json={"grants": {owner.subject: "admin"}},
            )
            await control.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (kb.id,))
            await owner.request("GET", "knowledge-bases", 503)
        assert (await owner.get(policy))["grants"] == {owner.subject: "admin"}
        assert (await owner.items("knowledge-bases"))[0]["knowledge_id"] == kb.id


async def test_catalogue_rechecks_grants_after_selecting_candidates(isolated_api):
    app = create_relrag_app()
    async with ASGIConductor(app), client_for(app) as client:
        owner = isolated_api(client, uid())
        viewer = isolated_api(client, uid())
        kb = await owner.create("Visibility changes during enumeration")
        await owner.grant(kb, (viewer, "viewer"))
        async with await AsyncConnection.connect(os.environ["DATABASE_URL"]) as control:
            # Delay exactly the first statement's snapshot before its candidate
            # reaches the advisory lock. Subsequent statements see committed ACLs.
            await control.execute("""
                CREATE SEQUENCE snapshot_gate;
                CREATE FUNCTION wait_once(k uuid) RETURNS boolean VOLATILE LANGUAGE plpgsql AS $$
                BEGIN
                    IF nextval('snapshot_gate') = 1 THEN
                        PERFORM pg_advisory_xact_lock_shared(hashtextextended(k::text, 42));
                    END IF;
                    RETURN true;
                END $$;
                ALTER TABLE kb_base RENAME TO base_rows;
                CREATE VIEW kb_base AS SELECT * FROM base_rows WHERE wait_once(id)
            """)
            await control.commit()
            await control.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 42))", (kb.id,)
            )
            async with asyncio.timeout(10), asyncio.TaskGroup() as group:
                listing = group.create_task(viewer.request("GET", "knowledge-bases", 503))
                try:
                    while True:
                        observed = await (
                            await control.execute("SELECT is_called FROM snapshot_gate")
                        ).fetchone()
                        if observed and observed[0]:
                            break
                        await asyncio.sleep(0.01)
                    assert not listing.done()
                    await owner.grant(kb)
                finally:
                    await control.commit()
        assert kb.id not in listing.result().text
        assert not await viewer.items("knowledge-bases")


async def test_no_confirmation_if_storage_does_not_apply_policy(isolated_api):
    app = create_relrag_app()
    async with ASGIConductor(app), client_for(app) as client:
        owner = isolated_api(client, uid())
        kb = await owner.create("Write confirmation")
        policy = kb.path + "/permissions"
        tag = (await owner.request("GET", policy)).headers["etag"]
        async with await AsyncConnection.connect(os.environ["DATABASE_URL"]) as control:
            await control.execute("""
                CREATE FUNCTION skip_change() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN RETURN NULL; END $$;
                CREATE TRIGGER skip_change BEFORE UPDATE ON kb_base
                FOR EACH ROW EXECUTE FUNCTION skip_change()
            """)
        await owner.request(
            "PUT",
            policy,
            503,
            headers={"If-Match": tag},
            json={"grants": {owner.subject: "admin", uid(): "viewer"}},
        )
        assert (await owner.get(policy))["grants"] == {owner.subject: "admin"}


@pytest.mark.parametrize("fault", ["expired", "expired_after_put", "retired_after_put"])
async def test_unowned_reservation_cannot_confirm_bytes(isolated_api, fault):
    app = create_relrag_app()
    async with ASGIConductor(app), client_for(app) as client:
        owner = isolated_api(client, uid())
        kb = await owner.create("Interrupted object transfer")
        key = uid()
        data = b"IMMUTABLE"
        meta = metadata(data)
        # Inject only at the database boundary. The HTTP command and S3 write
        # use the real adapters. The public catalogue is the sole success oracle.
        with_claim = fault == "expired"
        async with await AsyncConnection.connect(os.environ["DATABASE_URL"]) as control:
            if with_claim:
                await control.execute("""
                    CREATE FUNCTION expire_claim() RETURNS trigger LANGUAGE plpgsql AS $$
                    BEGIN NEW.deadline = clock_timestamp()-interval '1 second'; RETURN NEW; END $$;
                    CREATE TRIGGER expire_claim BEFORE INSERT ON kb_operations
                    FOR EACH ROW EXECUTE FUNCTION expire_claim()
                """)
            elif fault == "expired_after_put":
                await control.execute("""
                    CREATE FUNCTION expire_claim() RETURNS trigger LANGUAGE plpgsql AS $$
                    BEGIN
                      UPDATE kb_operations SET deadline=clock_timestamp()-interval '1 second'
                      WHERE token IS NOT NULL;
                      RETURN NEW;
                    END $$;
                    CREATE TRIGGER expire_claim AFTER INSERT ON kb_objects
                    FOR EACH ROW EXECUTE FUNCTION expire_claim()
                """)
            else:
                await control.execute("""
                    CREATE FUNCTION expire_claim() RETURNS trigger LANGUAGE plpgsql AS $$
                    BEGIN NEW.retired_at = clock_timestamp(); RETURN NEW; END $$;
                    CREATE TRIGGER expire_claim BEFORE INSERT ON kb_objects
                    FOR EACH ROW EXECUTE FUNCTION expire_claim()
                """)
        await owner.upload(kb, data, meta, op_id=key, expected=409)
        assert not await owner.items(kb.path + "/files")
        await owner.request("GET", f"{kb.path}/operations/{key}", 404)
        async with await AsyncConnection.connect(os.environ["DATABASE_URL"]) as control:
            await control.execute("DROP FUNCTION expire_claim() CASCADE")
        accepted = await owner.upload(kb, data, meta, op_id=key)
        assert (await owner.request("GET", kb.version(accepted) + "/original")).content == data
        assert len(await owner.items(kb.path + "/files")) == 1


async def test_reindex_rejects_overlapping_and_changed_commands(isolated_api):
    app = create_relrag_app()
    async with ASGIConductor(app), client_for(app) as client:
        owner = isolated_api(client, uid())
        kb = await owner.create("Reindex retries")
        original = await owner.upload(kb, b"INDEX")
        member = await owner.get(kb.file(original))
        await owner.reindex(kb, member, expected=409)
        # Simulate a terminal processing error in the paused worker's private queue.
        async with await AsyncConnection.connect(os.environ["DATABASE_URL"]) as control:
            await control.execute(
                "UPDATE kb_jobs SET state='failed' WHERE version_id=%s", (original["version_id"],)
            )
        key = uid()
        accepted = await owner.reindex(kb, member, op_id=key)
        await owner.reindex(kb, dict(member, version_id=uid()), op_id=key, expected=409)
        await owner.reindex(kb, member, expected=409)
        assert (await owner.get(kb.operation(accepted)))["state"] == "accepted"
