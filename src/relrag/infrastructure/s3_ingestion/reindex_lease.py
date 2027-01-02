"""Short, renewable S3 upload and refresh leases. Only an abandoned claim may be retried."""

import asyncio
import logging
from collections.abc import Coroutine
from datetime import datetime
from typing import Any, NamedTuple
from uuid import UUID

import psycopg
from psycopg.sql import SQL
from psycopg_pool import AsyncConnectionPool

from relrag.application.use_cases.document.load_document import SourceConflict

log = logging.getLogger(__name__)
HEARTBEAT_SECONDS = 20
MAX_ATTEMPTS = 3

# For processing inbox rows, next_attempt_at is the earliest time another
# worker may claim the event. Keep claimed_at immutable for the entire attempt.
ACTIVE_EVENT = SQL(
    "id=%s AND claimed_at=%s AND state='processing' AND next_attempt_at > clock_timestamp()"
)


class EventClaim(NamedTuple):
    id: int
    claimed_at: datetime

    async def renew(self, conn: psycopg.AsyncConnection) -> bool:
        cursor = await conn.execute(
            SQL(
                "UPDATE s3_event_inbox SET next_attempt_at=clock_timestamp() + interval '60 seconds' "
                "WHERE {} RETURNING id"
            ).format(ACTIVE_EVENT).as_string(),
            tuple(self),
        )
        return bool(await cursor.fetchone())

    async def require_current(self, conn: psycopg.AsyncConnection) -> None:
        # This update also locks the claim until the publishing transaction commits.
        if not await self.renew(conn):
            raise SourceConflict("S3 inbox claim expired or was superseded")


class Claim(NamedTuple):
    id: int
    claimed_at: datetime
    knowledge: str
    reference: str
    logical: UUID
    version: str
    digest: bytes
    document: UUID
    attempts: int
    operation_id: UUID | None = None

    async def renew(self, conn: psycopg.AsyncConnection) -> bool:
        cursor = await conn.execute(
            """UPDATE s3_reindex_job
               SET lease_until=clock_timestamp() + interval '60 seconds'
               WHERE id=%s AND claimed_at=%s AND status IS NULL
                 AND lease_until > clock_timestamp() RETURNING id""",
            (self.id, self.claimed_at),
        )
        return bool(await cursor.fetchone())


async def claim_next(pool: AsyncConnectionPool, domain: str, collection: UUID) -> Claim | None:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """UPDATE s3_reindex_job
               SET claimed_at=clock_timestamp(), attempts=attempts+1,
                   lease_until=clock_timestamp() + interval '60 seconds'
               WHERE id=(
                   SELECT id FROM s3_reindex_job
                   WHERE domain=%s AND collection_id=%s AND status IS NULL
                     AND (claimed_at IS NULL OR lease_until <= clock_timestamp())
                   ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED
               ) RETURNING id, claimed_at, knowledge_id, external_ref_id, logical_id,
                           source_version_id, content_sha256, document_id, attempts, operation_id""",
            (domain, collection),
        )
        row = await cursor.fetchone()
        return Claim(*row) if row else None


async def while_claimed(
    pool: AsyncConnectionPool, job: Claim | EventClaim, work: Coroutine[Any, Any, int | None]
) -> int | None:
    """Wait outside SQL transactions. Stop work on cancellation or loss of ownership."""
    task = asyncio.create_task(work)
    try:
        while True:
            done, _ = await asyncio.wait((task,), timeout=HEARTBEAT_SECONDS)
            if done:
                return task.result()
            try:
                async with asyncio.timeout(15), pool.connection() as conn:
                    if not await job.renew(conn):
                        return None
            except (TimeoutError, psycopg.Error):
                log.warning("Unable to renew S3 %s %s", type(job).__name__, job.id)
                return None
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
