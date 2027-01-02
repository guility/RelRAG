"""Opt in with RELRAG_TEST_KNOWLEDGE=1 on a disposable, isolated local stack."""

import asyncio
import hashlib
import os
import runpy
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from io import BytesIO
from types import SimpleNamespace
from typing import LiteralString
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from botocore.exceptions import ClientError
from psycopg import AsyncConnection
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from sqlalchemy import create_engine, pool

from relrag.config import get_settings
from relrag.infrastructure.knowledge.objects import Originals
from relrag.infrastructure.knowledge.search import PublishedSearch
from relrag.infrastructure.knowledge.worker import Publisher
from relrag.infrastructure.persistence.postgres.connection import create_pool
from relrag.infrastructure.s3_ingestion.config import load_domain_configs

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        os.getenv("RELRAG_TEST_KNOWLEDGE") != "1",
        reason="requires a local S3 domain and PostgreSQL writer/reader",
    ),
]


@pytest.fixture
def storage():
    (domain,) = load_domain_configs()
    return Originals(domain), f"knowledge/{domain.name}/{uuid4()}"


async def test_sealed_original_ranges_and_idempotent_delete(storage):
    objects, key = storage
    payload = b"document" * 100_000
    try:
        await objects.put(key, BytesIO(payload), len(payload), hashlib.sha256(payload).hexdigest())
        for start, end in ((0, len(payload) - 1), (5, 7), (len(payload) - 1, len(payload) - 1)):
            data = b"".join([b async for b in objects.read(key, start, end)])
            assert data == payload[start : end + 1]
    finally:
        await objects.delete(key)
    await objects.delete(key)
    with pytest.raises(ClientError) as exc:
        await anext(objects.read(key, 0, 0))
    assert exc.value.response["ResponseMetadata"]["HTTPStatusCode"] == 404


@pytest.fixture
async def stack(storage):
    """Use private tables and unique S3 keys, even if a worker is already running."""
    settings = get_settings()
    assert settings.embedding_provider == "hashing" and not settings.vision_model
    ns = "test_kb_" + uuid4().hex
    engine = create_engine(
        settings.database_url.replace("postgresql://", "postgresql+psycopg://"),
        poolclass=pool.NullPool,
    )
    with engine.begin() as c:
        c.exec_driver_sql(f"CREATE SCHEMA {ns}")
        c.exec_driver_sql(f"SET LOCAL search_path = {ns},public")
        with Operations.context(MigrationContext.configure(c)):
            runpy.run_path("alembic/versions/022_knowledge_catalogue.py")["upgrade"]()
            runpy.run_path("alembic/versions/023_read_epochs.py")["upgrade"]()
            runpy.run_path("alembic/versions/024_knowledge_indexes.py")["upgrade"]()
        c.exec_driver_sql(f"CREATE SCHEMA {ns}_lag")
        c.exec_driver_sql(
            f"CREATE VIEW {ns}_lag.kb_segments AS SELECT * FROM kb_segments WHERE position=0"
        )
        c.exec_driver_sql(
            f"CREATE VIEW {ns}_lag.kb_objects AS SELECT * FROM kb_objects WHERE false"
        )
    objects, key = storage
    try:
        async with AsyncExitStack() as contexts:

            async def isolated(dsn: str, path: str) -> AsyncConnectionPool:
                p = create_pool(make_conninfo(dsn, options=f"-csearch_path={path},public"))
                await p.open()
                contexts.push_async_callback(p.close)
                return p

            writer = await isolated(settings.database_url, ns)
            reader = await isolated(os.environ["RELRAG_READER_DATABASE_URL"], ns)
            lag = await isolated(os.environ["RELRAG_READER_DATABASE_URL"], f"{ns}_lag,{ns}")

            k, f, v, work, tag = (uuid4() for _ in range(5))

            async def scalar(
                statement: LiteralString,
                args: tuple[object, ...] = (),
                connection_pool: AsyncConnectionPool = writer,
            ) -> object:
                async with connection_pool.connection() as connection:
                    row = await (await connection.execute(statement, args)).fetchone()
                    assert row is not None
                    return row[0]

            async def execute(statement: LiteralString, args: tuple[object, ...] = ()) -> None:
                async with writer.connection() as connection:
                    await connection.execute(statement, args)

            assert await scalar("SELECT pg_is_in_recovery()", connection_pool=reader)
            for _ in range(100):
                if await scalar(
                    "SELECT to_regclass(%s) IS NOT NULL",
                    (f"{ns}_lag.kb_objects",),
                    connection_pool=lag,
                ):
                    break
                await asyncio.sleep(0.02)
            data = b"ORBIT research\nORBIT research"
            digest = hashlib.sha256(data).hexdigest()
            await objects.put(key, BytesIO(data), len(data), digest)
            await execute("INSERT INTO kb_objects(object_key) VALUES(%s)", (key,))
            await execute(
                "INSERT INTO kb_base(id,domain,name,grants) VALUES(%s,%s,'unit','{}')",
                (k, objects.domain),
            )
            await execute(
                "INSERT INTO kb_files VALUES(%s,%s,%s,'owner','test')", (f, objects.domain, k)
            )
            await execute(
                """INSERT INTO kb_versions VALUES(%s,%s,'1','note.txt','text/plain',%s,%s,%s)""",
                (v, f, len(data), digest, key),
            )
            await execute(
                "INSERT INTO kb_jobs(id,knowledge_id,file_id,version_id,etag) VALUES(%s,%s,%s,%s,%s)",
                (work, k, f, v, tag),
            )
            await execute(
                "INSERT INTO kb_members(knowledge_id,file_id,version_id,etag,work_id) VALUES(%s,%s,%s,%s,%s)",
                (k, f, v, tag, work),
            )
            yield SimpleNamespace(
                schema=ns,
                engine=engine,
                write=execute,
                read=scalar,
                objects=objects,
                key=key,
                work=work,
                worker=Publisher(writer, reader, objects, settings),
                delayed=Publisher(writer, lag, objects, settings),
                writer=writer,
                reader=reader,
                settings=settings,
                lag=lag,
            )
    finally:
        with engine.begin() as c:
            c.exec_driver_sql(f"DROP SCHEMA {ns}_lag CASCADE")
            c.exec_driver_sql(f"DROP SCHEMA {ns} CASCADE")
        await objects.delete(key)


async def test_populated_catalogue_upgrade_includes_pack_after_first_ten_thousand(stack):
    """Backfill existing bindings, then publish one real original through the worker."""
    s = stack
    vector = (await s.worker.provider.embed(["background"]))[0]
    # Downgrade only the fixture's private schema. S3 is not involved in the
    # synthetic history. The final binding uses the ordinary object and worker.
    with s.engine.begin() as c:
        c.exec_driver_sql(f"SET LOCAL search_path = {s.schema},public")
        with Operations.context(MigrationContext.configure(c)):
            epochs = runpy.run_path("alembic/versions/023_read_epochs.py")
            indexes = runpy.run_path("alembic/versions/024_knowledge_indexes.py")
            indexes["downgrade"]()
            epochs["downgrade"]()
            c.exec_driver_sql("""
                CREATE TEMP TABLE seed ON COMMIT DROP AS
                    SELECT gen_random_uuid() f,gen_random_uuid() v,gen_random_uuid() w,
                           gen_random_uuid() tag,b.id k,b.domain
                    FROM kb_base b CROSS JOIN generate_series(1,10000);
                INSERT INTO kb_objects(object_key) SELECT v::text FROM seed;
                INSERT INTO kb_files SELECT f,domain,k,'owner',f::text FROM seed;
                INSERT INTO kb_versions SELECT v,f,'1','old.txt','text/plain',10,
                    repeat('0',64),v::text FROM seed;
                INSERT INTO kb_jobs(id,knowledge_id,file_id,version_id,etag,state,published_at)
                    SELECT w,k,f,v,tag,'published',now() FROM seed;
                INSERT INTO kb_members(knowledge_id,file_id,version_id,etag,work_id,published_id)
                    SELECT k,f,v,tag,w,w FROM seed
            """)
            c.exec_driver_sql(
                """INSERT INTO kb_segments
                        (work_id,element_id,position,location,content,embedding,embedding_space)
                   SELECT w,gen_random_uuid(),0,'{}','background',%s::vector,%s FROM seed""",
                (str(vector), s.settings.embedding_space),
            )
            epochs["upgrade"]()
            indexes["upgrade"]()
    assert await s.read("SELECT count(*) FROM kb_manifest") == 10_000
    assert await s.worker.process_one()
    assert await s.read("SELECT count(*) FROM kb_manifest") == 10_001
    search = PublishedSearch(s.writer, s.reader, s.objects.domain, s.worker.provider, s.settings)
    row = {
        "id": await s.read("SELECT id FROM kb_base"),
        "epoch": await s.read("SELECT epoch FROM kb_base"),
        "generation": await s.read("SELECT generation FROM kb_base"),
    }
    for mode in ("vector", "fts", "hybrid"):
        page = await search.execute(
            row, "ORBIT research", None, 1, {"retrieval_mode": mode}, False
        )
        assert page["results"][0]["pack_id"] == str(s.work)
        assert page["results"][0]["content"] == "ORBIT research"


async def test_zero_norm_cannot_be_published(stack, monkeypatch):
    async def empty_vectors(texts: list[str]) -> list[list[float]]:
        return [[0.0] * stack.settings.embedding_dimensions for _ in texts]

    monkeypatch.setattr(stack.worker.provider, "embed", empty_vectors)
    assert await stack.worker.process_one()
    assert await stack.read("SELECT published_id FROM kb_members") is None
    assert await stack.read("SELECT state FROM kb_jobs") == "failed"


async def test_delayed_reader_and_worker_restart(stack):
    s = stack
    generation = await s.read("SELECT generation FROM kb_base")
    assert await s.delayed.process_one()
    assert await s.read("SELECT state FROM kb_jobs") == "awaiting_publication"
    assert await s.read("SELECT published_id FROM kb_members") is None
    assert await s.read("SELECT generation FROM kb_base") == generation
    assert await s.read("SELECT count(*) FROM kb_segments") == 2
    await s.write("UPDATE kb_jobs SET next_attempt_at=now()")
    assert await s.worker.process_one()
    assert await s.read("SELECT state FROM kb_jobs") == "published"
    assert await s.read("SELECT published_id FROM kb_members") == s.work
    assert await s.read("SELECT generation FROM kb_base") != generation
    assert (
        await s.read("SELECT count(DISTINCT element_id) FROM kb_segments", connection_pool=s.reader)
        == 2
    )
    assert not await s.worker.process_one()


async def test_bounded_scheduler_drains_accepted_jobs(stack):
    from relrag.infrastructure.knowledge.worker import run

    s = stack
    await s.write(
        """WITH bases AS (
             INSERT INTO kb_base(domain,name,grants)
             SELECT %s,'parallel-'||i,'{}' FROM generate_series(1,19) AS i RETURNING id
           ), accepted AS (
             INSERT INTO kb_jobs(knowledge_id,file_id,version_id,etag)
             SELECT b.id,m.file_id,m.version_id,gen_random_uuid()
             FROM bases b CROSS JOIN kb_members m RETURNING *
           )
           INSERT INTO kb_members(knowledge_id,file_id,version_id,etag,work_id)
           SELECT knowledge_id,file_id,version_id,etag,id FROM accepted""",
        (s.objects.domain,),
    )
    task = asyncio.create_task(run(s.writer, s.reader, s.objects, s.settings))
    try:
        async with asyncio.timeout(20):
            while (
                not task.done() and await s.read("SELECT count(published_id) FROM kb_members") < 20
            ):
                await asyncio.sleep(0.05)
        assert not task.done()
        assert await s.read("SELECT count(DISTINCT published_id) FROM kb_members") == 20
        assert await s.read("SELECT count(*) FROM kb_segments") == 40
        assert not await s.worker.process_one()
        assert await s.read("SELECT count(*) FROM kb_jobs WHERE attempt=1") == 20
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_repeated_lost_leases_end_in_a_discoverable_failure(stack):
    s = stack
    await s.write("""UPDATE kb_jobs SET state='indexing',attempt=5,
                     lease_until=now()-interval '1 second',claim=gen_random_uuid()""")
    assert await s.worker.process_one()
    assert await s.read("SELECT state='failed' AND lease_until IS NULL FROM kb_jobs")
    assert not await s.worker.process_one()


async def test_failed_delete_does_not_starve_other_tombstones(stack, monkeypatch):
    s = stack
    keys = sorted(s.objects.prefix + str(uuid4()) for _ in range(2))
    for key in keys:
        await s.write("INSERT INTO kb_objects(object_key,retired_at) VALUES (%s,now())", (key,))
    deleted: list[str] = []

    async def remove(key: str) -> None:
        if key == keys[0]:
            raise TimeoutError
        deleted.append(key)

    monkeypatch.setattr(s.objects, "delete", remove)
    with pytest.raises(TimeoutError):
        await s.worker.clean_one()
    assert await s.worker.clean_one()
    assert deleted == [keys[1]]
    assert await s.read("SELECT swept_at IS NULL FROM kb_objects WHERE object_key=%s", (keys[0],))


async def test_connection_loss_during_wal_barrier_is_unavailable(stack):
    from relrag.application.knowledge import Rejected
    from relrag.infrastructure.knowledge.durability import confirm

    async with stack.writer.connection() as conn:
        await conn.close()
        with pytest.raises(Rejected) as error:
            await confirm(conn)
        assert error.value.status == 503


async def test_lost_sync_after_probe_prevents_untested_publication(stack, monkeypatch):
    from relrag.application.knowledge import Rejected

    s = stack

    class InterruptedReader:
        @asynccontextmanager
        async def connection(self):
            async with s.reader.connection() as conn:
                yield conn
            monkeypatch.setenv("RELRAG_SYNC_STANDBY_NAME", "different-peer")

    lost = Publisher(s.writer, InterruptedReader(), s.objects, s.settings)
    with pytest.raises(Rejected):
        await lost.process_one()
    assert await s.read("SELECT published_id FROM kb_members") is None
    assert await s.read("SELECT state FROM kb_jobs") == "awaiting_publication"


async def test_postgres_durability_rejects_wrong_writer_peer_and_missing_config(stack, monkeypatch):
    from relrag.application.knowledge import Rejected
    from relrag.infrastructure.knowledge.durability import confirm, wait_for_flush

    s = stack
    name = os.environ["RELRAG_SYNC_STANDBY_NAME"]
    async with s.writer.connection() as writer:
        await confirm(writer)
        # A future WAL position cannot have reached the peer. Keep real WAL replay running.
        with pytest.raises(Rejected) as lagged:
            await wait_for_flush(writer, name, "FFFFFFFE/FFFFFFFF")
        assert lagged.value.status == 503
        await writer.execute("SET LOCAL synchronous_commit TO 'local'")
        with pytest.raises(Rejected):
            await confirm(writer)
    async with s.reader.connection() as standby:
        with pytest.raises(Rejected) as wrong_role:
            await confirm(standby)
        assert wrong_role.value.status == 503
    async with s.writer.connection() as writer:
        monkeypatch.setenv("RELRAG_SYNC_STANDBY_NAME", "different-peer")
        with pytest.raises(Rejected):
            await confirm(writer)
        monkeypatch.delenv("RELRAG_SYNC_STANDBY_NAME")
        with pytest.raises(Rejected):
            await confirm(writer)
        monkeypatch.delenv("RELRAG_READER_DATABASE_URL")
        await confirm(writer)


async def test_worker_stops_before_claim_and_irreversible_delete_on_loss_of_peer(
    stack, monkeypatch
):
    from relrag.application.knowledge import Rejected

    s = stack
    name = os.environ["RELRAG_SYNC_STANDBY_NAME"]
    monkeypatch.setenv("RELRAG_SYNC_STANDBY_NAME", "different-peer")
    with pytest.raises(Rejected):
        await s.worker.process_one()
    assert await s.read("SELECT state FROM kb_jobs") == "accepted"
    monkeypatch.setenv("RELRAG_SYNC_STANDBY_NAME", name)
    await s.write("""UPDATE kb_members SET state='retained',expires_at=now()-interval '1 day',
                     deletion_id=gen_random_uuid()""")

    class InterruptedReader:
        @asynccontextmanager
        async def connection(self):
            async with s.reader.connection() as conn:
                yield conn
            monkeypatch.setenv("RELRAG_SYNC_STANDBY_NAME", "different-peer")

    lost = Publisher(s.writer, InterruptedReader(), s.objects, s.settings)
    with pytest.raises(Rejected):
        await lost.clean_one()
    assert await s.read("SELECT swept_at IS NULL FROM kb_objects")
    assert b"".join([b async for b in s.objects.read(s.key, 0, 4)]) == b"ORBIT"
    monkeypatch.setenv("RELRAG_SYNC_STANDBY_NAME", name)
    assert await s.worker.clean_one()


async def test_delayed_job_rebuilds_stale_embedding_space_before_publish(stack):
    s = stack
    assert await s.delayed.process_one()
    first = await s.read("SELECT generation_id FROM kb_jobs")
    await s.write("UPDATE kb_jobs SET next_attempt_at=now()")
    settings = s.settings.model_copy(update={"embedding_model_revision": "revised-fixture"})
    replacement = Publisher(s.writer, s.reader, s.objects, settings)
    assert await replacement.process_one()
    assert await s.read("SELECT published_id FROM kb_members") == s.work
    assert (
        await s.read("SELECT DISTINCT embedding_space FROM kb_segments") == settings.embedding_space
    )
    assert await s.read("SELECT generation_id FROM kb_jobs") != first


async def test_retired_pages_wait_for_rollback_window_and_last_reader(stack):
    s = stack
    assert await s.worker.process_one()
    next_work = uuid4()
    await s.write(
        """INSERT INTO kb_jobs(id,knowledge_id,file_id,version_id,etag)
                     SELECT %s,knowledge_id,file_id,version_id,etag FROM kb_members""",
        (next_work,),
    )
    await s.write("UPDATE kb_members SET work_id=%s", (next_work,))
    assert await s.worker.process_one()
    assert not await s.worker.clean_one()
    await s.write("UPDATE kb_jobs SET updated_at=now()-interval '2 days'")
    assert not await s.worker.clean_one()
    await s.write(
        "UPDATE kb_manifest SET retired_at=now()-interval '2 days' WHERE until_epoch IS NOT NULL"
    )
    async with s.writer.connection() as conn:
        await conn.execute(
            "SELECT pg_advisory_xact_lock_shared(hashtextextended(id::text,0)) FROM kb_base"
        )
        assert not await s.worker.clean_one()
        assert await s.read("SELECT count(*) FROM kb_segments") == 4
    assert await s.worker.clean_one()
    assert await s.read("SELECT count(*) FROM kb_segments WHERE work_id=%s", (s.work,)) == 0
    assert await s.read("SELECT count(*) FROM kb_segments WHERE work_id=%s", (next_work,)) == 2
    assert await s.read("SELECT count(*) FROM kb_jobs") == 2
    assert b"".join([b async for b in s.objects.read(s.key, 0, 4)]) == b"ORBIT"


async def test_failed_partial_stage_cleanup_preserves_failure_receipt(stack):
    s = stack
    assert await s.delayed.process_one()
    await s.write("UPDATE kb_jobs SET state='failed',updated_at=now()-interval '2 days'")
    assert await s.worker.clean_one()
    assert await s.read("SELECT count(*) FROM kb_segments") == 0
    assert await s.read("SELECT state FROM kb_jobs") == "failed"
    assert await s.read("SELECT count(*) FROM kb_versions") == 1


async def test_purge_obeys_live_readers_and_retention_deadline(stack):
    s = stack
    assert await s.worker.process_one()
    await s.write("""UPDATE kb_members SET state='retained',expires_at=now()+interval '45 days',
                     deletion_id=gen_random_uuid()""")
    assert not await s.worker.clean_one()
    await s.write("UPDATE kb_members SET expires_at=now()-interval '1 second'")
    async with s.writer.connection() as conn:
        await conn.execute(
            "SELECT pg_advisory_xact_lock_shared(hashtextextended(id::text,0)) FROM kb_base"
        )
        assert not await s.worker.clean_one()
    assert await s.delayed.clean_one()
    assert b"".join([b async for b in s.objects.read(s.key, 0, 4)]) == b"ORBIT"
    assert await s.read("SELECT count(*) FROM kb_segments") == 0
    assert await s.read("SELECT count(*) FROM kb_members") == 0
    assert await s.read("SELECT count(*) FROM kb_versions") == 0
    for _ in range(10):
        if await s.read("SELECT swept_at IS NOT NULL FROM kb_objects"):
            break
        await asyncio.sleep(0.05)
        await s.worker.clean_one()
    with pytest.raises(ClientError):
        await anext(s.objects.read(s.key, 0, 1))


async def test_busy_oldest_tombstone_cannot_starve_another_base(stack):
    s = stack
    await s.write("""UPDATE kb_members SET state='retained',expires_at=now()-interval '2 days',
                     deletion_id=gen_random_uuid()""")
    first = await s.read("SELECT id FROM kb_base")
    second, file, version, job, tag = [uuid4() for _ in range(5)]
    key = s.objects.prefix + str(uuid4())
    await s.write(
        "INSERT INTO kb_base(id,domain,name,grants) VALUES(%s,%s,'other','{}')",
        (second, s.objects.domain),
    )
    await s.write(
        "INSERT INTO kb_files VALUES(%s,%s,%s,'owner','other')", (file, s.objects.domain, second)
    )
    await s.write("INSERT INTO kb_objects(object_key) VALUES(%s)", (key,))
    await s.write(
        """INSERT INTO kb_versions VALUES(%s,%s,'1','note.txt','text/plain',1,'x',%s)""",
        (version, file, key),
    )
    await s.write(
        """INSERT INTO kb_jobs(id,knowledge_id,file_id,version_id,etag) VALUES(%s,%s,%s,%s,%s)""",
        (job, second, file, version, tag),
    )
    await s.write(
        """INSERT INTO kb_members(knowledge_id,file_id,version_id,etag,state,expires_at,deletion_id,work_id)
                     VALUES(%s,%s,%s,%s,'retained',now()-interval '1 day',gen_random_uuid(),%s)""",
        (second, file, version, tag, job),
    )
    async with s.writer.connection() as conn:
        await conn.execute(
            "SELECT pg_advisory_xact_lock_shared(hashtextextended(%s,0))", (str(first),)
        )
        await s.worker.clean_one()
        await s.worker.clean_one()
        assert await s.read("SELECT count(*) FROM kb_members") == 1
        assert await s.read("SELECT knowledge_id FROM kb_members") == first


async def test_orphan_retirement_does_not_remove_a_new_same_content_incarnation(stack):
    s = stack
    abandoned = s.objects.prefix + uuid4().hex
    data = b"ORBIT research\nORBIT research"

    async def late_put() -> None:
        await s.objects.put(abandoned, BytesIO(data), len(data), hashlib.sha256(data).hexdigest())

    try:
        await s.write("INSERT INTO kb_objects(object_key) VALUES (%s)", (abandoned,))
        await s.write(
            "UPDATE kb_objects SET created_at=now()-interval '3 hours' WHERE object_key=%s",
            (s.key,),
        )
        assert not await s.worker.clean_one()
        await s.write("UPDATE kb_objects SET created_at=now()-interval '3 hours'")
        for _ in range(10):
            await s.worker.clean_one()
            if await s.read(
                "SELECT swept_at IS NOT NULL FROM kb_objects WHERE object_key=%s", (abandoned,)
            ):
                break
            await asyncio.sleep(0.05)
        await late_put()
        await s.write(
            "UPDATE kb_objects SET swept_at=now()-interval '2 hours' WHERE object_key=%s",
            (abandoned,),
        )
        assert await s.worker.clean_one()
        with pytest.raises(ClientError):
            await anext(s.objects.read(abandoned, 0, 1))
        assert b"".join([b async for b in s.objects.read(s.key, 0, len(data) - 1)]) == data
    finally:
        await s.objects.delete(abandoned)


async def test_failed_partial_index_and_expired_claim_recovery(stack):
    s = stack
    attempts = 0
    original = s.worker.provider
    s.worker.settings = s.settings.model_copy(update={"embedding_batch_size": 1})

    class FlakyModel:
        async def embed(self, texts):
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                raise TimeoutError
            return await original.embed(texts)

    s.worker.provider = FlakyModel()
    assert await s.worker.process_one()
    assert await s.read("SELECT count(*) FROM kb_segments") == 1
    assert await s.read("SELECT state='indexing' AND next_attempt_at IS NOT NULL FROM kb_jobs")
    assert await s.read("SELECT published_id FROM kb_members") is None
    await s.write("UPDATE kb_jobs SET next_attempt_at=now()")
    assert await s.worker.process_one()
    assert await s.read("SELECT count(*) FROM kb_segments") == 2
    assert await s.read("SELECT published_id FROM kb_members") == s.work
    assert await s.read("SELECT attempt FROM kb_jobs") == 2


async def test_lease_reclaim_blocks_old_worker_writes(stack):
    s = stack
    original = s.worker.provider
    replacement = Publisher(s.writer, s.reader, s.objects, s.settings)

    class PausedModel:
        async def embed(self, texts):
            assert not await replacement.process_one()
            await s.write("UPDATE kb_jobs SET lease_until=now()-interval '1 second'")
            assert await replacement.process_one()
            return await original.embed(texts)

    s.worker.provider = PausedModel()
    assert await s.worker.process_one()
    assert await s.read("SELECT count(*) FROM kb_segments") == 2
    assert await s.read("SELECT state='published' AND attempt=2 FROM kb_jobs")


@pytest.mark.parametrize(
    "change",
    ["UPDATE kb_members SET etag=gen_random_uuid()", "UPDATE kb_jobs SET claim=gen_random_uuid()"],
)
async def test_changed_membership_or_claim_blocks_late_publication(stack, change):
    s = stack
    generation = await s.read("SELECT generation FROM kb_base")

    class PausedReader:
        @asynccontextmanager
        async def connection(self):
            async with s.reader.connection() as conn:
                yield conn
            await s.write(change)

    paused = Publisher(s.writer, PausedReader(), s.objects, s.settings)
    assert await paused.process_one()
    assert await s.read("SELECT generation FROM kb_base") == generation
    assert await s.read("SELECT published_id FROM kb_members") is None


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE kb_versions SET size_bytes=0",
        "UPDATE kb_versions SET sha256='damaged'",
        "UPDATE kb_versions SET filename='file.xml',media_type='invalid'",
    ],
)
async def test_terminal_failure_and_exhausted_retries_keep_original(stack, change):
    s = stack
    await s.write(change)
    await s.write("UPDATE kb_jobs SET attempt=4")
    assert await s.worker.process_one()
    assert await s.read("SELECT state='failed' AND next_attempt_at IS NULL FROM kb_jobs")
    assert not await s.worker.process_one()
    assert b"".join([b async for b in s.objects.read(s.key, 0, 4)]) == b"ORBIT"


async def test_reindex_keeps_generations_separate_and_element_ids_stable(stack):
    s = stack
    assert await s.worker.process_one()
    old = await s.read("SELECT array_agg(element_id ORDER BY position) FROM kb_segments")
    old_generation = await s.read("SELECT generation FROM kb_base")
    next_work = uuid4()
    await s.write(
        """INSERT INTO kb_jobs(id,knowledge_id,file_id,version_id,etag)
                     SELECT %s,knowledge_id,file_id,version_id,etag FROM kb_members""",
        (next_work,),
    )
    await s.write("UPDATE kb_members SET work_id=%s", (next_work,))
    assert await s.delayed.process_one()
    assert await s.read("SELECT published_id FROM kb_members") == s.work
    assert await s.read("SELECT generation FROM kb_base") == old_generation
    await s.write("UPDATE kb_jobs SET next_attempt_at=now() WHERE id=%s", (next_work,))
    assert await s.worker.process_one()
    assert await s.read("SELECT published_id FROM kb_members") == next_work
    assert await s.read("SELECT generation FROM kb_base") != old_generation
    assert await s.read("SELECT state FROM kb_jobs WHERE id=%s", (s.work,)) == "superseded"
    assert await s.read("SELECT epoch FROM kb_base") == 2
    assert await s.read("SELECT work_id FROM kb_manifest WHERE until_epoch IS NULL") == next_work
    assert await s.read("SELECT work_id FROM kb_manifest WHERE until_epoch=2") == s.work
    for work in [s.work, next_work]:
        assert (
            await s.read(
                "SELECT array_agg(element_id ORDER BY position) FROM kb_segments WHERE work_id=%s",
                (work,),
            )
            == old
        )


async def test_domain_fences_job_and_gc_and_busy_file_is_not_purged(stack):
    s = stack
    await s.write("UPDATE kb_base SET domain='another-zone'")
    await s.write("""UPDATE kb_members SET state='retained',expires_at=now()-interval '1 day',
                     deletion_id=gen_random_uuid()""")
    assert not await s.worker.clean_one()
    await s.write("UPDATE kb_members SET state='attached'")
    assert not await s.worker.process_one()
    await s.write("UPDATE kb_base SET domain=%s", (s.objects.domain,))
    await s.write("UPDATE kb_members SET state='retained'")
    async with s.writer.connection() as conn:
        await conn.execute("SELECT FROM kb_files FOR UPDATE")
        assert not await s.worker.clean_one()
    await s.write("UPDATE kb_members SET deletion_id=NULL")
    assert not await s.worker.clean_one()
    assert await s.read("SELECT count(*) FROM kb_versions") == 1


@pytest.mark.parametrize(
    ("filename", "media", "data"),
    [("empty.csv", "text/csv", b","), ("separator.txt", "text/plain", b"---")],
)
async def test_empty_extraction_fails_without_hidden_retries(stack, filename, media, data):
    s = stack
    key = s.objects.prefix + str(uuid4())
    try:
        digest = hashlib.sha256(data).hexdigest()
        await s.objects.put(key, BytesIO(data), len(data), digest)
        await s.write("INSERT INTO kb_objects(object_key) VALUES (%s)", (key,))
        await s.write(
            """UPDATE kb_versions SET filename=%s,media_type=%s,
                         object_key=%s,size_bytes=%s,sha256=%s""",
            (filename, media, key, len(data), digest),
        )
        assert await s.worker.process_one()
        assert await s.read("SELECT state='failed' AND attempt=1 FROM kb_jobs")
        assert not await s.worker.process_one()
    finally:
        await s.objects.delete(key)


async def test_workers_recover_after_startup_outage_and_slow_original_does_not_block_others(
    stack, monkeypatch
):
    from relrag.infrastructure.knowledge.worker import run

    s = stack
    monkeypatch.setenv("RELRAG_KB_WORKERS", "2")
    first_blocked = asyncio.Event()
    release = asyncio.Event()

    class SlowStorage:
        domain = s.objects.domain
        prefix = s.objects.prefix

        async def read(self, key: str, start: int, end: int) -> AsyncIterator[bytes]:
            if not first_blocked.is_set():
                first_blocked.set()
                await release.wait()
            async for part in s.objects.read(key, start, end):
                yield part

        async def delete(self, key: str) -> None:
            await s.objects.delete(key)

    class RecoveringPool:
        def __init__(self, upstream: AsyncConnectionPool, errors: int) -> None:
            self.upstream = upstream
            self.errors = errors

        def connection(self) -> AbstractAsyncContextManager[AsyncConnection]:
            if self.errors:
                self.errors -= 1
                raise ConnectionError
            return self.upstream.connection()

    # Same original independently attached to a second knowledge base.
    kb = uuid4()
    await s.write(
        "INSERT INTO kb_base(id,domain,name,grants) VALUES (%s,%s,'copy','{}')",
        (kb, s.objects.domain),
    )
    await s.write(
        """INSERT INTO kb_jobs(knowledge_id,file_id,version_id,etag)
                     SELECT %s,file_id,version_id,gen_random_uuid() FROM kb_members""",
        (kb,),
    )
    await s.write(
        """INSERT INTO kb_members(knowledge_id,file_id,version_id,etag,work_id)
                     SELECT knowledge_id,file_id,version_id,etag,id FROM kb_jobs WHERE knowledge_id=%s""",
        (kb,),
    )
    task = asyncio.create_task(
        run(RecoveringPool(s.writer, 2), RecoveringPool(s.reader, 1), SlowStorage(), s.settings)
    )
    try:
        async with asyncio.timeout(12):
            await first_blocked.wait()
            while not await s.read("SELECT count(*) FROM kb_jobs WHERE state='published'"):
                await asyncio.sleep(0.05)
            assert await s.read("SELECT published_id FROM kb_members WHERE knowledge_id=%s", (kb,))
            release.set()
            while await s.read("SELECT count(*) FROM kb_jobs WHERE state='published'") < 2:
                await asyncio.sleep(0.05)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
