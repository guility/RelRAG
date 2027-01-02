"""Recoverable publication of immutable document versions.

The writer owns claims and bindings. Expensive I/O happens outside transactions.
Every page of the staged index requires a fresh claim, and only a successful
probe on the serving connection pool permits the final compare-and-swap.
"""

import asyncio
import hashlib
import json
import logging
import os
import re
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from typing import Protocol
from uuid import UUID, uuid5

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from relrag.application.dto.chunking_config import ChunkingConfig
from relrag.application.knowledge import Rejected
from relrag.application.use_cases.document.source_locations import anchored_chunks
from relrag.application.use_cases.embedding_validation import validate_embedding_batch
from relrag.config import Settings
from relrag.domain.value_objects import ChunkingStrategy
from relrag.infrastructure.chunking.recursive_chunker import RecursiveChunker
from relrag.infrastructure.document_parsers.registry import parse_file
from relrag.infrastructure.embedding.provider_factory import create_embedding_provider
from relrag.infrastructure.knowledge.durability import confirm
from relrag.infrastructure.s3_ingestion.worker import MAX_OBJECT_BYTES

logger = logging.getLogger(__name__)
_STEP_TIMEOUT = 240  # Leave time to record an error before the five-minute lease expires.
_ATTEMPTS = 5


class _Connections(Protocol):
    def connection(self) -> AbstractAsyncContextManager[AsyncConnection]: ...


class _StoredOriginals(Protocol):
    domain: str
    prefix: str

    def read(self, key: str, start: int, end: int) -> AsyncIterator[bytes]: ...
    async def delete(self, key: str) -> None: ...


@dataclass(frozen=True)
class _Claim:
    work: UUID
    token: UUID
    generation: UUID
    version: UUID
    knowledge: UUID
    file: UUID
    etag: UUID
    state: str
    attempt: int
    key: str
    name: str
    media_type: str
    size: int
    digest: str


class _LostClaim(Exception):
    """The writer reassigned, superseded or withdrew this job."""


class _InvalidOriginal(Exception):
    """An immutable original cannot yield any searchable data."""


def _parse(job: _Claim, data: bytes) -> list[tuple[UUID, dict[str, object], str]]:
    if hashlib.sha256(data).hexdigest() != job.digest or data.isspace():
        raise _InvalidOriginal
    parsed = parse_file(data, job.name, job.media_type)
    config = ChunkingConfig(1000, 150, ChunkingStrategy.RECURSIVE)
    chunker = RecursiveChunker()
    chunks, locations = anchored_chunks(
        parsed.text, parsed.source_segments, lambda unit: chunker.chunk(unit, config)
    )
    result = []
    occurrences: dict[str, int] = {}
    for index, (text, loc) in enumerate(zip(chunks, locations, strict=True)):
        # Separator-only blocks carry no lexical features. Preserve the original
        # coordinates and numbering of the blocks on either side.
        if not re.search(r"\w", text):
            continue
        location = loc or {"version": 1, "type": "text_block", "block": index + 1}
        # Keep unchanged citations valid through reindex and distinguish repeated chunks.
        identity = json.dumps([location, text], sort_keys=True)
        occurrences[identity] = occurrences.get(identity, 0) + 1
        element = uuid5(job.version, f"{identity}:{occurrences[identity]}")
        result.append((element, location, text))
    if not result:
        raise _InvalidOriginal
    return result


class Publisher:
    """One scheduler may run several bounded consumers of the PostgreSQL queue."""

    def __init__(
        self,
        pool: _Connections,
        reader: _Connections,
        originals: _StoredOriginals,
        settings: Settings,
    ) -> None:
        self.pool = pool
        self.reader = reader
        self.objects = originals
        self.settings = settings
        self.provider = create_embedding_provider(settings)
        self._sweep_cursor = ""
        self._expiry_cursor: tuple[datetime | None, UUID | None] = (None, None)

    async def _claim(self) -> _Claim | None:
        async with self.pool.connection() as conn:
            await confirm(conn)
            row = await (
                await conn.execute(
                    """WITH candidate AS (
                     SELECT j.id, v.object_key, v.filename, v.media_type, v.size_bytes, v.sha256,
                       CASE WHEN j.state='awaiting_publication' AND EXISTS (
                         SELECT FROM kb_segments s WHERE s.work_id=j.id AND s.position=0
                           AND s.embedding_space=%s
                       ) THEN j.generation_id END AS resume_generation
                     FROM kb_jobs j
                     JOIN kb_base b ON b.id=j.knowledge_id
                     JOIN kb_members m ON m.knowledge_id=b.id AND m.file_id=j.file_id
                       AND m.version_id=j.version_id AND m.work_id=j.id AND m.etag=j.etag
                     JOIN kb_versions v ON v.id=j.version_id
                     WHERE b.domain=%s AND m.state='attached'
                       AND j.state IN ('accepted','processing','indexing','awaiting_publication')
                       AND (j.lease_until IS NULL OR j.lease_until <= now())
                       AND (j.next_attempt_at IS NULL OR j.next_attempt_at <= now())
                     ORDER BY j.accepted_at, j.id LIMIT 1 FOR UPDATE OF j SKIP LOCKED
                )
                UPDATE kb_jobs j SET claim=gen_random_uuid(), lease_until=now()+interval '5 minutes',
                    state=CASE WHEN c.resume_generation IS NOT NULL
                               THEN 'awaiting_publication' ELSE 'processing' END,
                    generation_id=COALESCE(c.resume_generation,gen_random_uuid()),
                    attempt=attempt+1, error=NULL, next_attempt_at=NULL, updated_at=now()
                FROM candidate c WHERE j.id=c.id
                RETURNING j.id,j.claim,j.generation_id,j.version_id,j.knowledge_id,j.file_id,j.etag,j.state,
                          j.attempt,c.object_key,c.filename,c.media_type,c.size_bytes,c.sha256""",
                    (self.settings.embedding_space, self.objects.domain),
                )
            ).fetchone()
            return _Claim(*row) if row else None

    async def _renew(self, conn: AsyncConnection, job: _Claim, stage: str) -> None:
        changed = await conn.execute(
            """UPDATE kb_jobs SET state=%s,lease_until=now()+interval '5 minutes',updated_at=now()
               WHERE id=%s AND claim=%s AND lease_until>clock_timestamp()
               AND state IN ('processing','indexing')""",
            (stage, job.work, job.token),
        )
        if not changed.rowcount:
            raise _LostClaim

    async def _stage(self, job: _Claim) -> None:
        if not 0 < job.size <= MAX_OBJECT_BYTES:
            raise _InvalidOriginal
        async with asyncio.timeout(_STEP_TIMEOUT):
            with BytesIO() as data:
                async for part in self.objects.read(job.key, 0, job.size - 1):
                    data.write(part)
                chunks = await asyncio.to_thread(_parse, job, data.getvalue())
        async with self.pool.connection() as conn:
            await self._renew(conn, job, "indexing")
            # Partial pages from an interrupted attempt were never visible.
            await conn.execute("DELETE FROM kb_segments WHERE work_id=%s", (job.work,))

        batch_size = min(self.settings.embedding_batch_size or 32, 64)
        for offset in range(0, len(chunks), batch_size):
            page = chunks[offset : offset + batch_size]
            async with asyncio.timeout(_STEP_TIMEOUT):
                vectors = await self.provider.embed(
                    [self.settings.embedding_document_prefix + text for _, _, text in page]
                )
            validate_embedding_batch(
                vectors,
                expected_count=len(page),
                expected_dimensions=self.settings.embedding_dimensions,
            )
            if any(not any(vector) for vector in vectors):
                raise _InvalidOriginal
            stage = "awaiting_publication" if offset + len(page) == len(chunks) else "indexing"
            async with self.pool.connection() as conn:
                await self._renew(conn, job, stage)
                async with conn.cursor() as cur:
                    await cur.executemany(
                        """INSERT INTO kb_segments
                           (work_id,element_id,position,location,content,embedding,embedding_space)
                           VALUES(%s,%s,%s,%s,%s,%s::vector,%s)""",
                        [
                            (
                                job.work,
                                element,
                                offset + i,
                                Jsonb(location),
                                text,
                                str(vectors[i]),
                                self.settings.embedding_space,
                            )
                            for i, (element, location, text) in enumerate(page)
                        ],
                    )

    async def _ready(self, job: _Claim) -> bool:
        # The last page and awaiting_publication are atomic. The staged generation
        # is the barrier: a renewed worker lease need not replay on every poll.
        async with self.pool.connection() as conn:
            expected = await (
                await conn.execute("SELECT count(*) FROM kb_segments WHERE work_id=%s", (job.work,))
            ).fetchone()
        async with self.reader.connection() as conn:
            probe = await (
                await conn.execute(
                    """SELECT count(*), bool_and(s.terms IS NOT NULL
                              AND (s.embedding <=> q.embedding) < 'Infinity'::float8)
                   FROM kb_jobs j
                   JOIN kb_segments q ON q.work_id=j.id AND q.position=0
                   JOIN kb_segments s ON s.work_id=j.id
                   WHERE j.id=%s AND j.generation_id=%s AND j.state='awaiting_publication'
                     AND s.embedding_space=%s AND vector_dims(s.embedding)=%s""",
                    (
                        job.work,
                        job.generation,
                        self.settings.embedding_space,
                        self.settings.embedding_dimensions,
                    ),
                )
            ).fetchone()
            return bool(expected and probe and expected[0] == probe[0] and probe[1])

    async def _publish(self, job: _Claim) -> None:
        async with self.pool.connection() as conn:
            await confirm(conn)
            member = await (
                await conn.execute(
                    """SELECT published_id FROM kb_members WHERE knowledge_id=%s AND file_id=%s
                   AND version_id=%s AND etag=%s AND work_id=%s AND state='attached'
                   FOR UPDATE""",
                    (job.knowledge, job.file, job.version, job.etag, job.work),
                )
            ).fetchone()
            if not member:
                raise _LostClaim
            changed = await conn.execute(
                """UPDATE kb_jobs SET state='published',published_at=now(),
                          updated_at=now(),claim=NULL,lease_until=NULL
                   WHERE generation_id=%s AND id=%s AND state='awaiting_publication'
                     AND claim=%s AND lease_until>clock_timestamp()""",
                (job.generation, job.work, job.token),
            )
            if not changed.rowcount:
                raise _LostClaim
            await conn.execute(
                "UPDATE kb_members SET published_id=%s WHERE knowledge_id=%s AND file_id=%s",
                (job.work, job.knowledge, job.file),
            )
            if member[0]:
                await conn.execute(
                    """UPDATE kb_jobs SET state='superseded',updated_at=now()
                       WHERE id=%s AND state='published'""",
                    (member[0],),
                )
            await conn.execute(
                "UPDATE kb_base SET generation=%s WHERE id=%s", (job.generation, job.knowledge)
            )

    async def _defer(self, job: _Claim, *, final: bool = False) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """UPDATE kb_jobs SET state=CASE WHEN %s THEN 'failed' ELSE state END,
                     next_attempt_at=CASE WHEN %s THEN NULL ELSE now()+%s*interval '1 second' END,
                     error='PROCESSING_FAILED',claim=NULL,lease_until=NULL,updated_at=now()
                   WHERE id=%s AND claim=%s AND lease_until>clock_timestamp()
                     AND state IN ('processing','indexing','awaiting_publication')""",
                (final, final, 2 ** min(4, job.attempt - 1), job.work, job.token),
            )

    async def process_one(self) -> bool:
        """Process one eligible receipt. Expired attempts are reclaimable after restart."""
        job = await self._claim()
        if not job:
            return False
        async with self.pool.connection() as conn:
            await confirm(conn)
        try:
            if job.state != "awaiting_publication":
                if job.attempt > _ATTEMPTS:
                    raise _InvalidOriginal
                await self._stage(job)
            if await self._ready(job):
                await self._publish(job)
            else:
                await self._defer(job)
        except _LostClaim:
            pass
        except Rejected:
            # No unconfirmed state transitions. The lease can be reclaimed on recovery.
            raise
        except _InvalidOriginal:
            await self._defer(job, final=True)
        except Exception as exc:
            logger.warning("Knowledge job %s: %s", job.work, type(exc).__name__)
            await self._defer(job, final=job.attempt >= _ATTEMPTS)
        return True

    async def _expire(self) -> bool:
        """Fence readers, lock the logical file, then recheck the exact deletion."""
        async with self.pool.connection() as conn:
            target = await (
                await conn.execute(
                    """SELECT m.knowledge_id,m.file_id,m.deletion_id,m.expires_at
                   FROM kb_members m JOIN kb_base b ON b.id=m.knowledge_id
                   WHERE m.state='retained' AND m.expires_at<=now() AND b.domain=%s
                   ORDER BY (m.expires_at,m.deletion_id) <= (%s::timestamptz,%s::uuid),
                            m.expires_at,m.deletion_id LIMIT 1""",
                    (self.objects.domain, *self._expiry_cursor),
                )
            ).fetchone()
            if not target:
                return False
            kb, file, deletion, deadline = target
            self._expiry_cursor = (deadline, deletion)
            locked = await (
                await conn.execute(
                    "SELECT pg_try_advisory_xact_lock(hashtextextended(%s,0))", (str(kb),)
                )
            ).fetchone()
            if not locked or not locked[0]:
                return False
            logical_file = await conn.execute(
                "SELECT FROM kb_files WHERE id=%s AND domain=%s FOR UPDATE SKIP LOCKED",
                (file, self.objects.domain),
            )
            if not logical_file.rowcount:
                return False
            confirmed = await conn.execute(
                """SELECT FROM kb_members WHERE file_id=%s AND knowledge_id=%s AND deletion_id=%s
                   AND state='retained' AND expires_at<=clock_timestamp()
                   AND NOT EXISTS (SELECT FROM kb_members WHERE file_id=%s AND knowledge_id<>%s)
                   FOR UPDATE""",
                (file, kb, deletion, file, kb),
            )
            if not confirmed.rowcount:
                return False
            await conn.execute(
                """UPDATE kb_objects o SET retired_at=now() FROM kb_versions v
                   WHERE o.object_key=v.object_key AND v.file_id=%s""",
                (file,),
            )
            await conn.execute("DELETE FROM kb_files WHERE id=%s", (file,))
            return True

    async def _retire(self) -> str | None:
        """Close a stale upload under the same row lock used to accept it."""
        async with self.pool.connection() as conn:
            candidate = await (
                await conn.execute(
                    """SELECT object_key FROM kb_objects o
                   WHERE object_key LIKE %s AND (
                     (retired_at IS NULL AND created_at<now()-interval '2 hours') OR
                     (retired_at IS NOT NULL AND (swept_at IS NULL
                          OR swept_at<now()-interval '30 days'
                          OR (swept_at<retired_at+interval '24 hours'
                              AND swept_at<now()-interval '1 hour'))))
                     AND NOT EXISTS (SELECT FROM kb_versions v WHERE v.object_key=o.object_key)
                   ORDER BY (o.object_key <= %s), o.object_key LIMIT 1 FOR UPDATE SKIP LOCKED""",
                    (self.objects.prefix + "%", self._sweep_cursor),
                )
            ).fetchone()
            if not candidate:
                return None
            key = str(candidate[0])
            # Rotate even if S3 rejects this DELETE. The database tombstone
            # remains retryable, without monopolizing subsequent sweeps.
            self._sweep_cursor = key
            # Recheck in a fresh snapshot after acquiring the lock. A concurrent
            # registration may have just committed its original reference.
            closed = await conn.execute(
                """UPDATE kb_objects SET retired_at=COALESCE(retired_at,now())
                   WHERE object_key=%s AND NOT EXISTS
                   (SELECT FROM kb_versions WHERE object_key=%s)""",
                (key, key),
            )
            return key if closed.rowcount else None

    async def _prune(self) -> bool:
        """Reclaim retired pages after a day, keeping receipt and source history."""
        async with self.pool.connection() as conn:
            candidates = await (
                await conn.execute(
                    """SELECT j.knowledge_id,j.id FROM kb_jobs j
                   JOIN kb_base b ON b.id=j.knowledge_id
                   LEFT JOIN kb_manifest m ON m.work_id=j.id
                   WHERE b.domain=%s AND j.state IN ('superseded','failed','withdrawn')
                     AND j.updated_at < now()-interval '24 hours'
                     AND (m.work_id IS NULL OR (m.until_epoch IS NOT NULL
                          AND m.retired_at < now()-interval '24 hours'))
                     AND EXISTS (SELECT FROM kb_segments s WHERE s.work_id=j.id)
                   ORDER BY j.updated_at LIMIT 16""",
                    (self.objects.domain,),
                )
            ).fetchall()
            for kb, work in candidates:
                # Shared readers of *either* search branch hold this writer-side lock.
                exclusive = await (
                    await conn.execute(
                        "SELECT pg_try_advisory_xact_lock(hashtextextended(%s,0))", (str(kb),)
                    )
                ).fetchone()
                if exclusive and exclusive[0]:
                    changed = await conn.execute(
                        """WITH page AS (
                            SELECT s.element_id FROM kb_segments s WHERE s.work_id=%s
                            AND NOT EXISTS (SELECT FROM kb_members WHERE published_id=s.work_id)
                            AND NOT EXISTS (SELECT FROM kb_manifest WHERE work_id=s.work_id
                              AND (until_epoch IS NULL OR retired_at>=now()-interval '24 hours'))
                            LIMIT 512)
                           DELETE FROM kb_segments s USING page
                           WHERE s.work_id=%s AND s.element_id=page.element_id""",
                        (work, work),
                    )
                    return bool(changed.rowcount)
            return False

    async def clean_one(self) -> bool:
        """Wait for the reader to witness the tombstone before external deletion."""
        async with self.pool.connection() as conn:
            await confirm(conn)
        expired = await self._expire() or await self._prune()
        key = await self._retire()
        if not key:
            return expired
        async with self.reader.connection() as conn:
            witness = await conn.execute(
                """SELECT FROM kb_objects WHERE object_key=%s AND retired_at IS NOT NULL
                   AND NOT EXISTS (SELECT FROM kb_versions WHERE object_key=%s)""",
                (key, key),
            )
            if not witness.rowcount:
                return expired
        # Unique keys never re-enter the live set. Periodic rechecks catch PUTs
        # that were in transit when their reservation expired.
        async with self.pool.connection() as conn:
            await confirm(conn)
        await self.objects.delete(key)
        async with self.pool.connection() as conn:
            await conn.execute("UPDATE kb_objects SET swept_at=now() WHERE object_key=%s", (key,))
        return True

    async def reader_busy(self) -> bool:
        """Back off on a lagging standby or long active reads, including non-local readers."""
        async with asyncio.timeout(1), self.reader.connection() as conn:
            signal = await (
                await conn.execute(
                    """SELECT COALESCE(pg_wal_lsn_diff(pg_last_wal_receive_lsn(),
                                                    pg_last_wal_replay_lsn()), 0) > 16777216
                          OR EXISTS (SELECT 1 FROM pg_stat_activity WHERE datname=current_database()
                                     AND state='active' AND backend_type='client backend'
                                     AND query_start < now()-interval '1 second')"""
                )
            ).fetchone()
            return bool(signal and signal[0])


async def run(
    pool: _Connections, reader: _Connections, originals: _StoredOriginals, settings: Settings
) -> None:
    """Bound active documents separately from API pools and restore capacity gradually."""
    worker = Publisher(pool, reader, originals, settings)
    maximum = max(1, min(8, int(os.getenv("RELRAG_KB_WORKERS", "2"))))
    budget = 1

    async def supervise() -> None:
        nonlocal budget
        healthy = 0
        while True:
            try:
                overloaded = await worker.reader_busy()
            except Exception as exc:
                logger.warning("Reader telemetry unavailable: %s", type(exc).__name__)
                overloaded = True
            healthy = 0 if overloaded else healthy + 1
            if overloaded:
                budget = 1
            elif healthy == 3:
                budget = min(maximum, budget + 1)
                healthy = 0
            await asyncio.sleep(1)

    async def consume(slot: int) -> None:
        while True:
            try:
                if slot < budget and await worker.process_one():
                    continue
            except Exception as exc:
                logger.warning("Knowledge queue unavailable: %s", type(exc).__name__)
            await asyncio.sleep(0.25)

    async def sweep() -> None:
        while True:
            worked = False
            try:
                worked = await worker.clean_one()
            except Exception as exc:
                logger.warning("Knowledge cleanup deferred: %s", type(exc).__name__)
            await asyncio.sleep(0.25 if worked else 5)

    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(supervise())
        tasks.create_task(sweep())
        for slot in range(maximum):
            tasks.create_task(consume(slot))
