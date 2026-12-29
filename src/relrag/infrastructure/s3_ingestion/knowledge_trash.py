"""Recover or expire the last managed membership, keeping shared content intact."""

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from relrag.infrastructure.s3_ingestion.extraction import lock_blob


async def restore_membership(conn: AsyncConnection, collection: UUID, ref: str, kb: str) -> bool:
    cursor = await conn.execute(
        """SELECT f.id, f.document_id, t.previous_state FROM logical_file f
           JOIN knowledge_file_trash t ON t.file_id=f.id
           WHERE f.collection_id=%s AND f.external_ref_id=%s AND t.knowledge_id=%s
             AND f.source_key='__relrag_refs/openwebui/' || f.external_ref_id || '.json'
             AND f.state='soft_deleted' AND f.delete_source='manual'
             AND t.expires_at > clock_timestamp()
             AND EXISTS (SELECT 1 FROM s3_external_file_tombstone s
                         WHERE s.external_ref_id=f.external_ref_id AND s.collection_id=f.collection_id
                           AND s.state='soft_deleted') FOR UPDATE OF f,t""",
        (collection, ref, kb),
    )
    row = await cursor.fetchone()
    if not row:
        # The gateway may have lost a successful acknowledgement before Open WebUI committed.
        # A retry may confirm exactly the restored membership, never create another one.
        active = await conn.execute(
            """SELECT f.id FROM logical_file f
               WHERE f.collection_id=%s AND f.external_ref_id=%s AND f.deleted_at IS NULL
                 AND f.state IN ('ready','pending','failed')
                 AND f.source_key='__relrag_refs/openwebui/' || f.external_ref_id || '.json'
                 AND f.metadata->'OpenWebUI-Knowledge-Ids'=jsonb_build_array(%s::text)
                 AND NOT (f.metadata ? 'OpenWebUI-Knowledge-Id')
                 AND NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone s
                                 WHERE s.external_ref_id=f.external_ref_id)
               FOR UPDATE OF f""", (collection, ref, kb),
        )
        return bool(await active.fetchone())
    await conn.execute(
        """UPDATE logical_file SET state=%s, deleted_at=NULL, delete_source=NULL, updated_at=now(),
           metadata=jsonb_set(metadata,'{OpenWebUI-Knowledge-Ids}',jsonb_build_array(%s::text))
           WHERE id=%s""", (row[2], kb, row[0]),
    )
    if row[1]:
        await conn.execute(
            "UPDATE document SET deleted_at=NULL, updated_at=now() WHERE id=%s", (row[1],)
        )
    await conn.execute(
        "DELETE FROM s3_external_file_tombstone WHERE external_ref_id=%s "
        "AND collection_id=%s AND state='soft_deleted'", (ref, collection),
    )
    await conn.execute("DELETE FROM knowledge_file_trash WHERE file_id=%s", (row[0],))
    return True


async def retained(conn: AsyncConnection, file_id: UUID) -> bool:
    # Generic write grants must not bypass the scoped restore or the grace period.
    await conn.execute("SELECT id FROM logical_file WHERE id=%s FOR UPDATE", (file_id,))
    cursor = await conn.execute("SELECT 1 FROM knowledge_file_trash WHERE file_id=%s", (file_id,))
    return bool(await cursor.fetchone())


async def purge_locked(
    conn: AsyncConnection, row: tuple[Any, ...], now: datetime, *, keep_blob: bool,
) -> None:
    """Requires the domain/blob lock. Both hard deletion paths share the durable outboxes."""
    if not row[9]:
        await conn.execute(
            """
            INSERT INTO s3_source_delete_outbox (
                domain, source_bucket, source_key, source_version_id,
                external_ref_id, state, attempts, created_at
            ) VALUES (%s, %s, %s, %s, %s, 'pending', 0, %s)
            ON CONFLICT (domain, source_bucket, source_key, source_version_id)
            DO UPDATE SET external_ref_id = EXCLUDED.external_ref_id,
                          state = 'pending', last_error = NULL, processed_at = NULL
            """,
            (row[4], row[6], row[7], row[8], row[10], now),
        )
    # The worker may have published between the permission check
    # and this transaction. Delete the actual linked document.
    cursor = await conn.execute(
        "DELETE FROM logical_file WHERE id = %s RETURNING document_id", (row[0],)
    )
    removed = await cursor.fetchone()
    if removed and removed[0]:
        await conn.execute(
            "DELETE FROM document WHERE id = %s AND NOT EXISTS "
            "(SELECT 1 FROM logical_file WHERE document_id = %s)",
            (removed[0], removed[0]),
        )
    if removed and row[3] and not keep_blob:
        cursor = await conn.execute(
            "SELECT 1 FROM logical_file WHERE domain = %s AND blob_key = %s LIMIT 1",
            (row[4], row[3]),
        )
        if await cursor.fetchone() is None:
            await conn.execute(
                """
                INSERT INTO s3_blob_delete_outbox (
                    domain, blob_key, state, attempts, created_at
                ) VALUES (%s, %s, 'pending', 0, %s)
                ON CONFLICT (domain, blob_key) DO UPDATE
                SET state = 'pending', last_error = NULL, processed_at = NULL
                """,
            (row[4], row[3], now),
            )


async def expire_files(pool: AsyncConnectionPool, domain: str, limit: int = 32) -> None:
    async with pool.connection() as conn:
        async with conn.transaction():
            cursor = await conn.execute(
                """SELECT f.id, f.blob_key FROM knowledge_file_trash t JOIN logical_file f ON f.id=t.file_id
                   WHERE t.expires_at <= now() AND f.domain=%s ORDER BY t.expires_at LIMIT %s""",
                (domain, limit),
            )
            candidates = await cursor.fetchall()
        for file_id, blob in candidates:
            async with conn.transaction():
                if blob:
                    await lock_blob(conn, domain, blob)
                cursor = await conn.execute(
                    """SELECT f.id, f.collection_id, f.document_id, f.blob_key, f.domain, f.state,
                              f.source_bucket, f.source_key, f.source_version_id, f.source_object_deleted,
                              f.external_ref_id, t.keep_blob
                       FROM logical_file f JOIN knowledge_file_trash t ON f.id=t.file_id
                       WHERE f.id=%s AND f.domain=%s AND f.blob_key IS NOT DISTINCT FROM %s
                         AND f.state='soft_deleted' AND f.delete_source='manual' AND t.expires_at <= now()
                         AND f.source_key='__relrag_refs/openwebui/' || f.external_ref_id || '.json'
                         AND NOT (f.metadata ? 'OpenWebUI-Knowledge-Id')
                         AND f.metadata->'OpenWebUI-Knowledge-Ids'='[]'::jsonb
                       FOR UPDATE OF f,t SKIP LOCKED""", (file_id, domain, blob),
                )
                row = await cursor.fetchone()
                if not row:
                    continue
                if row[9]:
                    await conn.execute(
                        "DELETE FROM s3_external_file_tombstone WHERE external_ref_id=%s", (row[10],),
                    )
                else:
                    await conn.execute(
                        "UPDATE s3_external_file_tombstone SET state='hard_deleted', updated_at=now() "
                        "WHERE external_ref_id=%s AND collection_id=%s", (row[10], row[1]),
                    )
                await purge_locked(conn, row, datetime.now(UTC), keep_blob=row[11])
