import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from relrag.application.dto.identity import RemovalTarget
from relrag.application.ports.s3_files import CatalogSession
from relrag.infrastructure.persistence.postgres.managed_files import read_file
from relrag.infrastructure.s3_ingestion.extraction import lock_blob
from relrag.infrastructure.s3_ingestion.knowledge_trash import (
    purge_locked,
    restore_membership,
    retained,
)


class PostgresFileCatalog:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    @asynccontextmanager
    async def session(self) -> AsyncIterator[CatalogSession]:
        async with self.pool.connection() as conn:
            yield _Session(conn)


async def _lock_last_membership(conn: AsyncConnection, row: tuple[Any, ...], kb: str) -> bool:
    """Serialize against add/remove and GC. Never infer exclusivity from missing metadata."""
    if row[3]:
        await lock_blob(conn, row[4], row[3])
    cursor = await conn.execute(
        """SELECT metadata FROM logical_file
           WHERE id=%s AND collection_id=%s AND external_ref_id=%s
             AND source_key=%s AND source_version_id=%s AND source_object_deleted=%s
             AND domain=%s AND blob_key IS NOT DISTINCT FROM %s
             AND state IN ('ready','pending','failed') AND deleted_at IS NULL
           FOR UPDATE""",
        (row[0], row[1], row[10], row[7], row[8], row[9], row[4], row[3]),
    )
    current = await cursor.fetchone()
    if not current or not isinstance(current[0], dict):
        return False
    metadata = current[0]
    ids = metadata.get("OpenWebUI-Knowledge-Ids", [])
    if not isinstance(ids, list):
        return False
    if "OpenWebUI-Knowledge-Id" in metadata:
        ids = [*ids, metadata["OpenWebUI-Knowledge-Id"]]
    return bool(ids) and all(value == kb for value in ids)


class _Session:
    def __init__(self, conn: AsyncConnection) -> None:
        self.conn = conn

    async def retention(self, index: UUID, days: int | None) -> tuple[Any, ...] | None:
        if days is not None:
            query = (
                "UPDATE collection SET knowledge_trash_days=%s, updated_at=now() "
                "WHERE id=%s AND deleted_at IS NULL RETURNING knowledge_trash_days"
            )
            values: tuple[Any, ...] = (days, index)
        else:
            query = "SELECT knowledge_trash_days FROM collection WHERE id=%s AND deleted_at IS NULL"
            values = (index,)
        return await (await self.conn.execute(query, values)).fetchone()

    async def reconcile(
        self,
        coll_id: UUID,
        knowledge_id: str,
        external_ref_ids: list[str],
        operation: str,
        require_ready: bool,
        replace: bool,
    ) -> int | None:
        requested = set(external_ref_ids)
        desired = requested if operation != "remove" else set()
        now = datetime.now(UTC)
        updated = 0
        # A strict reindex must see every requested original ready before changing
        # any links. Keep stale rows in the locked snapshot for reconciliation.
        cursor = await self.conn.execute(
            """SELECT id, external_ref_id, metadata FROM logical_file lf
               WHERE collection_id = %(collection)s AND state IN ('ready','pending','failed')
                 AND external_ref_id IS NOT NULL
                 AND (external_ref_id = ANY(%(refs)s)
                      OR (%(replace)s AND (metadata->'OpenWebUI-Knowledge-Ids' ? %(kb)s
                           OR metadata->>'OpenWebUI-Knowledge-Id' = %(kb)s)))
                 AND (NOT %(strict)s OR external_ref_id <> ALL(%(refs)s) OR (
                     state = 'ready' AND deleted_at IS NULL
                     AND source_key = '__relrag_refs/openwebui/' || external_ref_id || '.json'
                     AND EXISTS (SELECT 1 FROM document d
                                 WHERE d.id=lf.document_id AND d.deleted_at IS NULL)
                     AND NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone t
                                     WHERE t.external_ref_id=lf.external_ref_id
                                       AND t.collection_id=lf.collection_id AND t.domain=lf.domain)
                 ))
               ORDER BY id FOR UPDATE""",
            {
                "collection": coll_id,
                "refs": external_ref_ids,
                "kb": knowledge_id,
                "strict": require_ready,
                "replace": replace,
            },
        )
        rows = await cursor.fetchall()
        # In particular, do not acknowledge removal before a queued
        # manifest has created the logical row carrying its initial KB.
        if (require_ready or not replace) and not requested.issubset(row[1] for row in rows):
            return None
        for logical_file_id, external_ref_id, current_metadata in rows:
            metadata = current_metadata if isinstance(current_metadata, dict) else {}
            current_ids = metadata.get("OpenWebUI-Knowledge-Ids")
            if not isinstance(current_ids, list):
                current_ids = []
            current_ids = list(
                dict.fromkeys(value for value in current_ids if isinstance(value, str))
            )
            legacy_id = metadata.get("OpenWebUI-Knowledge-Id")
            if isinstance(legacy_id, str) and legacy_id not in current_ids:
                current_ids.append(legacy_id)

            reconciled_ids = list(current_ids)
            if external_ref_id in desired and knowledge_id not in reconciled_ids:
                reconciled_ids.append(knowledge_id)
            elif external_ref_id not in desired:
                reconciled_ids = [value for value in reconciled_ids if value != knowledge_id]
            if legacy_id == knowledge_id and external_ref_id not in desired:
                metadata.pop("OpenWebUI-Knowledge-Id", None)

            if (
                reconciled_ids != current_ids
                or legacy_id == knowledge_id
                and external_ref_id not in desired
            ):
                metadata["OpenWebUI-Knowledge-Ids"] = reconciled_ids
                await self.conn.execute(
                    "UPDATE logical_file SET metadata = %s::jsonb, updated_at = %s WHERE id = %s",
                    (json.dumps(metadata, ensure_ascii=False), now, logical_file_id),
                )
                updated += 1
        return updated

    async def catalog(
        self, coll_id: UUID, source_bucket: str, source_key: str, version_id: str
    ) -> tuple[Any, ...] | None:
        cursor = await self.conn.execute(
            "SELECT id, external_ref_id, state FROM logical_file "
            "WHERE collection_id = %s AND source_bucket = %s AND source_key = %s "
            "AND source_version_id = %s",
            (coll_id, source_bucket, source_key, version_id),
        )
        return await cursor.fetchone()

    async def read(
        self, collection_id: UUID, file_reference: str, view: str, delegated: bool
    ) -> tuple[Any, ...] | None:
        return await read_file(self.conn, collection_id, file_reference, view, delegated)

    async def passages(
        self, document_id: UUID, collection_id: UUID, file_id: UUID, knowledge: str | None
    ) -> list[tuple[Any, ...]]:
        cur = await self.conn.execute(
            """SELECT ch.id,ch.content,ch.source_location FROM chunk ch
               JOIN pack p ON p.id=ch.pack_id JOIN pack_collection pc ON pc.pack_id=p.id
               JOIN logical_file lf ON lf.document_id=p.document_id
               WHERE p.document_id=%s AND p.deleted_at IS NULL AND pc.collection_id=%s
                 AND lf.id=%s AND lf.state='ready' AND lf.deleted_at IS NULL
                 AND (lf.metadata->'OpenWebUI-Knowledge-Ids' ? %s OR
                      lf.metadata->>'OpenWebUI-Knowledge-Id'=%s)
               ORDER BY ch.position""",
            (document_id, collection_id, file_id, knowledge, knowledge),
        )
        return await cur.fetchall()

    async def pending(self, collection_id: UUID, file_reference: str) -> tuple[Any, ...] | None:
        event = await self.conn.execute(
            """SELECT e.state FROM s3_event_inbox e
               JOIN collection c ON c.classification::text=e.domain
               WHERE c.id=%s AND e.object_path=%s AND NOT e.is_directory
                 AND e.event_type='create' AND e.state IN ('pending','processing','failed')
               ORDER BY e.id DESC LIMIT 1""",
            (collection_id, f"__relrag_refs/openwebui/{file_reference}.json"),
        )
        return await event.fetchone()

    async def find(self, file_reference: str) -> tuple[Any, ...] | None:
        cursor = await self.conn.execute(
            "SELECT id, collection_id, document_id, blob_key, domain, state, "
            "source_bucket, source_key, source_version_id, source_object_deleted, external_ref_id "
            "FROM logical_file WHERE external_ref_id = %s OR id::text = %s "
            "ORDER BY (external_ref_id = %s) DESC LIMIT 1",
            (file_reference, file_reference, file_reference),
        )
        return await cursor.fetchone()

    async def classification(self, requested_collection_id: UUID) -> tuple[Any, ...] | None:
        cursor = await self.conn.execute(
            "SELECT classification FROM collection WHERE id = %s AND deleted_at IS NULL",
            (requested_collection_id,),
        )
        return await cursor.fetchone()

    async def delete(
        self,
        row: tuple[Any, ...] | None,
        removal: RemovalTarget | None,
        mode: str,
        file_reference: str,
        collection_id: UUID,
        domain: str,
        principal: str,
    ) -> tuple[bool, int | None]:
        now = datetime.now(UTC)
        if row and not removal and mode == "hard" and row[3]:
            await lock_blob(self.conn, row[4], row[3])
        if row and not removal and await retained(self.conn, row[0]):
            return False, None
        expiry = None
        if removal and row:
            if not await _lock_last_membership(self.conn, row, removal.knowledge_id):
                # A lost response may be retried. Never extend the original deadline.
                existing = await self.conn.execute(
                    "SELECT expires_at FROM knowledge_file_trash WHERE file_id=%s AND knowledge_id=%s "
                    "AND expires_at > now() FOR UPDATE",
                    (row[0], removal.knowledge_id),
                )
                saved = await existing.fetchone()
                if not saved:
                    return False, None
                return True, int(saved[0].timestamp())
            archive = await self.conn.execute(
                """INSERT INTO knowledge_file_trash
                       (file_id, knowledge_id, previous_state, keep_blob, expires_at)
                   SELECT f.id, %s, f.state, %s, date_trunc('second', now())
                          + make_interval(days => c.knowledge_trash_days)
                   FROM logical_file f JOIN collection c ON c.id=f.collection_id WHERE f.id=%s
                   RETURNING expires_at""",
                (removal.knowledge_id, removal.keep_blob, row[0]),
            )
            saved = await archive.fetchone()
            if not saved:
                raise RuntimeError("Managed file disappeared under lock")
            expiry = int(saved[0].timestamp())
            await self.conn.execute(
                """UPDATE logical_file SET metadata=jsonb_set(metadata - 'OpenWebUI-Knowledge-Id',
                   '{OpenWebUI-Knowledge-Ids}', '[]'::jsonb) WHERE id=%s""",
                (row[0],),
            )
        tombstone_ref = row[10] if row and row[10] else file_reference
        needs_tombstone = (
            not row
            or (mode == "soft" and bool(row[10]))
            or (mode == "hard" and bool(row[10]) and not row[9])
        )
        if needs_tombstone:
            await self.conn.execute(
                """
                INSERT INTO s3_external_file_tombstone (
                    external_ref_id, domain, collection_id, principal_id, state, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (external_ref_id) DO UPDATE
                SET state = CASE
                        WHEN s3_external_file_tombstone.state = 'hard_deleted' THEN 'hard_deleted'
                        ELSE EXCLUDED.state
                    END,
                    principal_id = EXCLUDED.principal_id,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    tombstone_ref,
                    domain,
                    collection_id,
                    principal,
                    "soft_deleted" if mode == "soft" else "hard_deleted",
                    now,
                    now,
                ),
            )
        elif mode == "hard":
            await self.conn.execute(
                "DELETE FROM s3_external_file_tombstone WHERE external_ref_id = %s",
                (tombstone_ref,),
            )
        if row and mode == "soft":
            cursor = await self.conn.execute(
                "UPDATE logical_file SET state = 'soft_deleted', delete_source = 'manual', "
                "deleted_at = %s, updated_at = %s WHERE id = %s AND state IN ('ready','pending','failed') "
                "RETURNING document_id",
                (now, now, row[0]),
            )
            updated = await cursor.fetchone()
            if updated and updated[0]:
                await self.conn.execute(
                    "UPDATE document SET deleted_at = %s, updated_at = %s "
                    "WHERE id = %s AND NOT EXISTS (SELECT 1 FROM logical_file "
                    "WHERE document_id = %s AND state = 'ready')",
                    (now, now, updated[0], updated[0]),
                )
        elif row:
            await purge_locked(self.conn, row, now, keep_blob=False)
        return True, expiry

    async def restore_membership(
        self, collection: UUID, file_reference: str, knowledge: str
    ) -> bool:
        return await restore_membership(self.conn, collection, file_reference, knowledge)

    async def find_deleted(
        self, file_reference: str
    ) -> tuple[tuple[Any, ...] | None, str, tuple[Any, ...] | None]:
        cursor = await self.conn.execute(
            "SELECT id, collection_id, document_id, external_ref_id FROM logical_file "
            "WHERE external_ref_id = %s OR id::text = %s "
            "ORDER BY (external_ref_id = %s) DESC LIMIT 1",
            (file_reference, file_reference, file_reference),
        )
        row = await cursor.fetchone()
        tombstone_ref = row[3] if row and row[3] else file_reference
        tombstone_cursor = await self.conn.execute(
            "SELECT state, collection_id FROM s3_external_file_tombstone WHERE external_ref_id = %s",
            (tombstone_ref,),
        )
        tombstone = await tombstone_cursor.fetchone()
        return row, tombstone_ref, tombstone

    async def restore(self, row: tuple[Any, ...] | None, tombstone_ref: str) -> bool:
        now = datetime.now(UTC)
        if row:
            if await retained(self.conn, row[0]):
                return False
            await self.conn.execute(
                "UPDATE logical_file SET state = CASE WHEN document_id IS NULL THEN 'pending' ELSE 'ready' END, delete_source = NULL, deleted_at = NULL, "
                "updated_at = %s WHERE id = %s AND state = 'soft_deleted'",
                (now, row[0]),
            )
        await self.conn.execute(
            "DELETE FROM s3_external_file_tombstone WHERE external_ref_id = %s "
            "AND state = 'soft_deleted'",
            (tombstone_ref,),
        )
        if row and row[2]:
            await self.conn.execute(
                "UPDATE document SET deleted_at = NULL, updated_at = %s WHERE id = %s",
                (now, row[2]),
            )
        return True
