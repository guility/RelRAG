"""Logical-file soft/hard deletion and restore endpoints for S3-backed uploads."""

import json
from datetime import UTC, datetime
from uuid import UUID

import falcon.asgi
from psycopg_pool import AsyncConnectionPool

from relrag.application.ports import PermissionChecker
from relrag.domain.value_objects import PermissionAction
from relrag.infrastructure.s3_ingestion.extraction import lock_blob
from relrag.interfaces.api.middleware.auth import RequestUser


def _is_openwebui_actor(user: RequestUser) -> bool:
    return user.actor == "open-webui" and user.issuer == "relrag-obo/open-webui"


class S3FileResource:
    """Manage RelRAG logical file references from adapters and direct S3 writers."""

    def __init__(self, pool: AsyncConnectionPool, permission_checker: PermissionChecker) -> None:
        self._pool = pool
        self._permission_checker = permission_checker

    async def on_put_knowledge_memberships(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        collection_id: str,
    ) -> None:
        """Replace a KB snapshot at reindex or change only the indicated file links."""
        user = getattr(req.context, "user", None)
        if not user or user.user_id == "anonymous":
            resp.status = falcon.HTTP_401
            resp.media = {"error": "Unauthorized"}
            return
        if getattr(user, "via_passthrough", False) and not _is_openwebui_actor(user):
            resp.status = falcon.HTTP_403
            resp.media = {"error": "Knowledge membership sync requires Open WebUI"}
            return
        try:
            coll_id = UUID(collection_id)
            body = await req.get_media()
            knowledge_id = body.get("knowledge_id")
            operation = body.get("operation", "replace")
            if operation not in ("replace", "add", "remove"):
                raise ValueError("Invalid membership operation")
            replace = operation == "replace"
            # A server without delta support must reject the request instead of
            # treating an incremental change as the complete KB.
            if replace:
                if "change_ref_ids" in body:
                    raise ValueError("Unexpected change_ref_ids for a snapshot")
                external_ref_ids = body.get("external_ref_ids")
                require_ready = body.get("require_ready", False)
            else:
                if "external_ref_ids" in body or "require_ready" in body:
                    raise ValueError("Cannot mix a snapshot with a membership change")
                external_ref_ids = body.get("change_ref_ids")
                require_ready = operation == "add"
            if not isinstance(require_ready, bool):
                raise ValueError("require_ready must be a boolean")
            if not isinstance(knowledge_id, str) or not knowledge_id.strip():
                raise ValueError("knowledge_id must be a non-empty string")
            knowledge_id = knowledge_id.strip()
            if (
                not isinstance(external_ref_ids, list)
                or (not replace and not external_ref_ids)
                or len(external_ref_ids) > 100_000
                or any(not isinstance(value, str) or not value for value in external_ref_ids)
            ):
                raise ValueError("Invalid file reference list")
            external_ref_ids = list(dict.fromkeys(external_ref_ids))
        except (ValueError, TypeError, AttributeError) as exc:
            resp.status = falcon.HTTP_400
            resp.media = {"error": str(exc) or "Invalid request"}
            return

        readable_collections = await self._permission_checker.resolve_search_scope(user.user_id, coll_id)
        # Open WebUI checks its own KB permissions and signs the delegated identity.
        # Direct callers must be able to write to the requested collection.
        delegated = isinstance(user, RequestUser) and _is_openwebui_actor(user)
        if coll_id not in readable_collections or (
            not delegated
            and not await self._permission_checker.check(user.user_id, coll_id, PermissionAction.WRITE)
        ):
            resp.status = falcon.HTTP_403
            resp.media = {"error": "Permission denied"}
            return

        requested = set(external_ref_ids)
        desired = requested if operation != "remove" else set()
        now = datetime.now(UTC)
        updated = 0
        async with self._pool.connection() as conn:
            async with conn.transaction():
                # A strict reindex must see every requested original ready before changing
                # any links. Keep stale rows in the locked snapshot for reconciliation.
                cursor = await conn.execute(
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
                    resp.status = falcon.HTTP_409
                    resp.media = {"error": "Knowledge snapshot contains missing or unready files"}
                    return
                for logical_file_id, external_ref_id, current_metadata in rows:
                    metadata = current_metadata if isinstance(current_metadata, dict) else {}
                    current_ids = metadata.get("OpenWebUI-Knowledge-Ids")
                    if not isinstance(current_ids, list):
                        current_ids = []
                    current_ids = list(dict.fromkeys(value for value in current_ids if isinstance(value, str)))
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

                    if reconciled_ids != current_ids or legacy_id == knowledge_id and external_ref_id not in desired:
                        metadata["OpenWebUI-Knowledge-Ids"] = reconciled_ids
                        await conn.execute(
                            "UPDATE logical_file SET metadata = %s::jsonb, updated_at = %s WHERE id = %s",
                            (json.dumps(metadata, ensure_ascii=False), now, logical_file_id),
                        )
                        updated += 1

        resp.status = falcon.HTTP_200
        resp.media = {"knowledge_id": knowledge_id, "updated": updated}
        if require_ready or not replace:
            resp.media["matched"] = len(requested)
        if not replace:
            resp.media["operation"] = operation

    async def on_get(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        collection_id: str,
    ) -> None:
        """Resolve a direct S3 source version to its logical-file ID for lifecycle operations."""
        user = getattr(req.context, "user", None)
        if not user:
            resp.status = falcon.HTTP_401
            resp.media = {"error": "Unauthorized"}
            return
        try:
            coll_id = UUID(collection_id)
        except ValueError:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "Invalid collection ID"}
            return
        source_bucket = req.get_param("source_bucket")
        source_key = req.get_param("source_key")
        version_id = req.get_param("version_id")
        if not source_bucket or not source_key or not version_id:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "source_bucket, source_key, and version_id are required"}
            return
        if not await self._permission_checker.check(user.user_id, coll_id, PermissionAction.WRITE):
            resp.status = falcon.HTTP_403
            resp.media = {"error": "Permission denied"}
            return

        async with self._pool.connection() as conn:
            cursor = await conn.execute(
                "SELECT id, external_ref_id, state FROM logical_file "
                "WHERE collection_id = %s AND source_bucket = %s AND source_key = %s "
                "AND source_version_id = %s",
                (coll_id, source_bucket, source_key, version_id),
            )
            row = await cursor.fetchone()
        if not row:
            resp.status = falcon.HTTP_404
            resp.media = {"error": "S3 source version is not indexed"}
            return
        resp.media = {
            "logical_file_id": str(row[0]),
            "external_ref_id": row[1],
            "state": row[2],
        }
        resp.status = falcon.HTTP_200

    async def on_get_content(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        file_reference: str,
    ) -> None:
        """Return indexed source text for an Open WebUI S3 file reference."""
        user = getattr(req.context, "user", None)
        if not user:
            resp.status = falcon.HTTP_401
            resp.media = {"error": "Unauthorized"}
            return

        requested_collection = req.get_param("collection_id")
        if not requested_collection:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "collection_id is required"}
            return
        try:
            collection_id = UUID(requested_collection)
        except ValueError:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "Invalid collection_id"}
            return

        readable_collections = await self._permission_checker.resolve_search_scope(
            user.user_id, collection_id
        )
        if collection_id not in readable_collections:
            resp.status = falcon.HTTP_403
            resp.media = {"error": "Permission denied"}
            return

        view = req.get_param("view") or "content"
        field = {
            "status": "NULL",
            "preview": "lf.preview",
        }.get(view, "coalesce(d.content, lf.extraction->>'text')")
        async with self._pool.connection() as conn:
            cursor = await conn.execute(
                f"""
                SELECT {field}, lf.state, ev.state, lf.preview IS NOT NULL,
                       lf.extraction IS NOT NULL OR d.id IS NOT NULL, d.id, lf.id
                FROM logical_file lf
                LEFT JOIN document d ON d.id = lf.document_id AND d.deleted_at IS NULL
                LEFT JOIN LATERAL (
                    SELECT state FROM s3_event_inbox e WHERE e.domain=lf.domain
                      AND e.bucket=lf.source_bucket AND e.object_path=lf.source_key
                      AND e.source_version_id IN (lf.source_version_id, 'v_' || lf.source_version_id)
                      AND NOT e.is_directory
                      AND e.event_type='create' ORDER BY id DESC LIMIT 1
                ) ev ON true
                WHERE lf.collection_id = %s
                  AND (lf.external_ref_id = %s OR lf.id::text = %s)
                  AND lf.deleted_at IS NULL
                  AND NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone t
                      WHERE t.collection_id=lf.collection_id AND t.domain=lf.domain
                      AND t.external_ref_id=lf.external_ref_id)
                  AND ((lf.state IN ('pending','failed') AND lf.document_id IS NULL)
                    OR (lf.state='ready' AND EXISTS (
                      SELECT 1 FROM pack p JOIN pack_collection pc ON pc.pack_id=p.id
                      WHERE p.document_id=d.id AND p.deleted_at IS NULL
                        AND pc.collection_id=lf.collection_id)))
                ORDER BY (lf.external_ref_id = %s) DESC, lf.created_at DESC LIMIT 1
                """, (collection_id, file_reference, file_reference, file_reference))
            row = await cursor.fetchone()
            if row and view == "passages":
                from relrag.application.use_cases.document.source_locations import (
                    passages_in_window,
                )

                if row[1] != "ready":
                    resp.status = falcon.HTTP_409
                    resp.media = {"error": "Index not ready"}
                    return
                start = req.get_param_as_int("start", min_value=0, default=0)
                end = req.get_param_as_int("end", min_value=start, default=start+5000)
                cur = await conn.execute(
                    """SELECT ch.id,ch.content,ch.source_location FROM chunk ch
                       JOIN pack p ON p.id=ch.pack_id JOIN pack_collection pc ON pc.pack_id=p.id
                       JOIN logical_file lf ON lf.document_id=p.document_id
                       WHERE p.document_id=%s AND p.deleted_at IS NULL AND pc.collection_id=%s
                         AND lf.id=%s AND lf.state='ready' AND lf.deleted_at IS NULL
                         AND (lf.metadata->'OpenWebUI-Knowledge-Ids' ? %s OR
                              lf.metadata->>'OpenWebUI-Knowledge-Id'=%s)
                       ORDER BY ch.position""", (row[5],collection_id,row[6],
                                                 req.get_param("knowledge_id"),req.get_param("knowledge_id")))
                resp.media = {"passages": list(passages_in_window(
                    row[0], await cur.fetchall(), start, min(end, start+50000)))}
                resp.status = falcon.HTTP_200
                return
            if not row and view == "status":
                event = await conn.execute(
                    """SELECT e.state FROM s3_event_inbox e
                       JOIN collection c ON c.classification::text=e.domain
                       WHERE c.id=%s AND e.object_path=%s AND NOT e.is_directory
                         AND e.event_type='create' AND e.state IN ('pending','processing','failed')
                       ORDER BY e.id DESC LIMIT 1""",
                    (collection_id, f"__relrag_refs/openwebui/{file_reference}.json"))
                pending = await event.fetchone()
                if pending:
                    resp.media = {"status": "failed" if pending[0] == "failed" else "parsing",
                                  "has_text": False, "has_preview": False}
                    resp.status = falcon.HTTP_200
                    return
        if not row or (view == "preview" and row[0] is None):
            resp.status = falcon.HTTP_404
            resp.media = {"error": "Logical file not found"}
            return
        if view == "status":
            state = row[1]
            # A crash after staging can exhaust the inbox without running the error handler.
            if state == "pending" and row[2] == "failed":
                state = "failed"
            elif state == "failed" and row[2] in ("pending", "processing"):
                state = "retrying"
            resp.media = {"status": state, "has_preview": row[3], "has_text": row[4]}
        elif view == "preview":
            resp.content_type = "application/octet-stream"
            resp.data = bytes(row[0])
        else:
            resp.media = {"content": row[0] or ""}
        resp.status = falcon.HTTP_200

    async def on_delete(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        file_reference: str,
    ) -> None:
        user = getattr(req.context, "user", None)
        if not user:
            resp.status = falcon.HTTP_401
            resp.media = {"error": "Unauthorized"}
            return
        mode = req.get_param("mode") or "soft"
        if mode not in {"soft", "hard"}:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "mode must be soft or hard"}
            return

        requested_collection = req.get_param("collection_id")
        # The gateway exposes Open WebUI's reversible removal only. The collection
        # must match the file and the delegated user still needs WRITE below.
        if getattr(user, "via_passthrough", False):
            if not _is_openwebui_actor(user) or mode != "soft":
                resp.status = falcon.HTTP_403
                resp.media = {"error": "Only Open WebUI soft deletion is allowed via passthrough"}
                return
            if not requested_collection:
                resp.status = falcon.HTTP_400
                resp.media = {"error": "collection_id is required via passthrough"}
                return
        try:
            requested_collection_id = UUID(requested_collection) if requested_collection else None
        except ValueError:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "Invalid collection_id"}
            return
        async with self._pool.connection() as conn:
            cursor = await conn.execute(
                "SELECT id, collection_id, document_id, blob_key, domain, state, "
                "source_bucket, source_key, source_version_id, source_object_deleted, external_ref_id "
                "FROM logical_file WHERE external_ref_id = %s OR id::text = %s "
                "ORDER BY (external_ref_id = %s) DESC LIMIT 1",
                (file_reference, file_reference, file_reference),
            )
            row = await cursor.fetchone()

        if row:
            collection_id = row[1]
            domain = row[4]
            if requested_collection_id and requested_collection_id != collection_id:
                resp.status = falcon.HTTP_404
                resp.media = {"error": "Logical file not found"}
                return
        else:
            if not requested_collection_id:
                resp.status = falcon.HTTP_400
                resp.media = {"error": "collection_id is required for an unindexed file"}
                return
            async with self._pool.connection() as conn:
                cursor = await conn.execute(
                    "SELECT classification FROM collection WHERE id = %s AND deleted_at IS NULL",
                    (requested_collection_id,),
                )
                collection_row = await cursor.fetchone()
            if not collection_row:
                resp.status = falcon.HTTP_404
                resp.media = {"error": "Search Index not found"}
                return
            collection_id = requested_collection_id
            domain = str(collection_row[0])

        action = PermissionAction.DELETE if mode == "hard" else PermissionAction.WRITE
        if not await self._permission_checker.check(user.user_id, collection_id, action):
            resp.status = falcon.HTTP_403
            resp.media = {"error": "Permission denied"}
            return

        now = datetime.now(UTC)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                tombstone_ref = row[10] if row and row[10] else file_reference
                needs_tombstone = (
                    not row
                    or (mode == "soft" and bool(row[10]))
                    or (mode == "hard" and bool(row[10]) and not row[9])
                )
                if needs_tombstone:
                    await conn.execute(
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
                            user.user_id,
                            "soft_deleted" if mode == "soft" else "hard_deleted",
                            now,
                            now,
                        ),
                    )
                elif mode == "hard":
                    await conn.execute(
                        "DELETE FROM s3_external_file_tombstone WHERE external_ref_id = %s",
                        (tombstone_ref,),
                    )
                if row and mode == "soft":
                    cursor = await conn.execute(
                        "UPDATE logical_file SET state = 'soft_deleted', delete_source = 'manual', "
                        "deleted_at = %s, updated_at = %s WHERE id = %s AND state IN ('ready','pending','failed') "
                        "RETURNING document_id",
                        (now, now, row[0]),
                    )
                    updated = await cursor.fetchone()
                    if updated and updated[0]:
                        await conn.execute(
                            "UPDATE document SET deleted_at = %s, updated_at = %s "
                            "WHERE id = %s AND NOT EXISTS (SELECT 1 FROM logical_file "
                            "WHERE document_id = %s AND state = 'ready')",
                            (now, now, updated[0], updated[0]),
                        )
                elif row:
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
                    if row[3]:
                        await lock_blob(conn, row[4], row[3])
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
                    if removed and row[3]:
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
        resp.status = falcon.HTTP_202 if (mode == "hard" or not row) else falcon.HTTP_200
        resp.media = {"status": "deleted", "mode": mode, "indexed": bool(row)}

    async def on_put(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        file_reference: str,
    ) -> None:
        user = getattr(req.context, "user", None)
        if not user:
            resp.status = falcon.HTTP_401
            resp.media = {"error": "Unauthorized"}
            return
        requested_collection = req.get_param("collection_id")
        if not requested_collection:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "collection_id is required"}
            return
        try:
            requested_collection_id = UUID(requested_collection)
        except ValueError:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "Invalid collection_id"}
            return

        async with self._pool.connection() as conn:
            cursor = await conn.execute(
                "SELECT id, collection_id, document_id, external_ref_id FROM logical_file "
                "WHERE external_ref_id = %s OR id::text = %s "
                "ORDER BY (external_ref_id = %s) DESC LIMIT 1",
                (file_reference, file_reference, file_reference),
            )
            row = await cursor.fetchone()
            tombstone_ref = row[3] if row and row[3] else file_reference
            tombstone_cursor = await conn.execute(
                "SELECT state, collection_id FROM s3_external_file_tombstone WHERE external_ref_id = %s",
                (tombstone_ref,),
            )
            tombstone = await tombstone_cursor.fetchone()
        if tombstone and tombstone[0] == "hard_deleted":
            resp.status = falcon.HTTP_410
            resp.media = {"error": "Hard-deleted files cannot be restored"}
            return
        if not row and not tombstone:
            resp.status = falcon.HTTP_404
            resp.media = {"error": "Logical file not found"}
            return
        collection_id = row[1] if row else (tombstone[1] if tombstone else requested_collection_id)
        if collection_id != requested_collection_id:
            resp.status = falcon.HTTP_404
            resp.media = {"error": "Logical file not found"}
            return
        if not await self._permission_checker.check(user.user_id, collection_id, PermissionAction.WRITE):
            resp.status = falcon.HTTP_403
            resp.media = {"error": "Permission denied"}
            return

        now = datetime.now(UTC)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                if row:
                    await conn.execute(
                        "UPDATE logical_file SET state = CASE WHEN document_id IS NULL THEN 'pending' ELSE 'ready' END, delete_source = NULL, deleted_at = NULL, "
                        "updated_at = %s WHERE id = %s AND state = 'soft_deleted'",
                        (now, row[0]),
                    )
                await conn.execute(
                    "DELETE FROM s3_external_file_tombstone WHERE external_ref_id = %s "
                    "AND state = 'soft_deleted'",
                    (tombstone_ref,),
                )
                if row and row[2]:
                    await conn.execute(
                        "UPDATE document SET deleted_at = NULL, updated_at = %s WHERE id = %s",
                        (now, row[2]),
                    )
        resp.status = falcon.HTTP_200
        resp.media = {"status": "restored"}
