"""Bounded PostgreSQL durability barriers for the configured physical standby."""

import asyncio
import os

from psycopg import AsyncConnection, Error
from psycopg.rows import tuple_row

from relrag.application.knowledge import unavailable


async def wait_for_flush(conn: AsyncConnection, standby: str, lsn: str) -> None:
    """Require exactly one healthy physical sender for this named standby."""
    try:
        async with asyncio.timeout(1.5), conn.cursor(row_factory=tuple_row) as cur:
            while True:
                # PostgreSQL can reuse its statistics snapshot inside a transaction.
                await cur.execute("SELECT pg_catalog.pg_stat_clear_snapshot()")
                await cur.execute(
                    """SELECT r.state='streaming' AND r.sync_state='sync'
                              AND (s.slot_type IS NULL OR s.slot_type='physical'),
                              r.flush_lsn >= %s::pg_lsn
                       FROM pg_catalog.pg_stat_replication AS r
                       LEFT JOIN pg_catalog.pg_replication_slots AS s ON s.active_pid=r.pid
                       WHERE r.application_name=%s""",
                    (lsn, standby),
                )
                peers = await cur.fetchall()
                if len(peers) != 1 or not peers[0][0]:
                    raise unavailable()
                if peers[0][1]:
                    return
                await asyncio.sleep(0.02)
    except (TimeoutError, Error):
        raise unavailable() from None


async def confirm(conn: AsyncConnection) -> None:
    """Fence an observed commit before a response, a worker action or S3 deletion.

    Capture the local flush position after the observation. A synchronous
    transaction reaches local flush before its commit can become visible.
    WAL insertion can be ahead of that point because unrelated transactions
    hold uncommitted row locks. Callers that made changes must also complete
    their own synchronous commit before external side effects.
    """
    standby = os.getenv("RELRAG_SYNC_STANDBY_NAME", "").strip()
    if not standby:
        if os.getenv("RELRAG_READER_DATABASE_URL"):
            raise unavailable()
        return

    try:
        async with asyncio.timeout(2), conn.cursor(row_factory=tuple_row) as cur:
            await cur.execute(
                """SELECT CASE WHEN NOT pg_catalog.pg_is_in_recovery()
                                 AND pg_catalog.current_setting('synchronous_commit')
                                     IN ('on','remote_apply')
                           THEN pg_catalog.pg_current_wal_flush_lsn() END"""
            )
            current = await cur.fetchone()
            if not current or not current[0]:
                raise unavailable()
            await wait_for_flush(conn, standby, str(current[0]))
    except (TimeoutError, Error):
        raise unavailable() from None
