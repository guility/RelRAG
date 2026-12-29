"""Logical-file soft/hard deletion and restore endpoints for S3-backed uploads."""

from uuid import UUID

import falcon.asgi

from relrag.application.ports import PermissionChecker
from relrag.application.ports.s3_files import FileCatalog
from relrag.domain.value_objects import PermissionAction
from relrag.interfaces.api.errors import forbidden
from relrag.interfaces.api.middleware.auth import RequestUser


def _is_openwebui_actor(user: RequestUser) -> bool:
    return user.actor == "open-webui" and user.issuer == "relrag-obo/open-webui"


class S3FileResource:
    """Manage RelRAG logical file references from adapters and direct S3 writers."""

    def __init__(self, catalog: FileCatalog, permission_checker: PermissionChecker) -> None:
        self._catalog = catalog
        self._permission_checker = permission_checker

    async def on_get_retention(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, collection_id: str,
    ) -> None:
        await self._retention(req, resp, collection_id)

    async def on_post_retention(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, collection_id: str,
    ) -> None:
        await self._retention(req, resp, collection_id)

    async def _retention(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, collection_id: str,
    ) -> None:
        user = getattr(req.context, "user", None)
        if not user:
            resp.status = falcon.HTTP_401
            return
        try:
            index = UUID(collection_id)
        except ValueError:
            resp.status = falcon.HTTP_400
            return
        if not await self._permission_checker.check(user.user_id, index, PermissionAction.ADMIN):
            resp.status = falcon.HTTP_403
            return
        if req.method == "POST":
            data = await req.get_media()
            days = data.get("days") if isinstance(data, dict) else None
            if type(days) is not int or not 1 <= days <= 3650:
                resp.status = falcon.HTTP_400
                resp.media = {"error": "days must be an integer from 1 to 3650"}
                return
        else:
            days = None
        async with self._catalog.session() as files:
            row = await files.retention(index, days)
        if not row:
            resp.status = falcon.HTTP_404
            return
        resp.media = {"days": row[0]}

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

        async with self._catalog.session() as files:
            updated = await files.reconcile(
                coll_id, knowledge_id, external_ref_ids, operation, require_ready, replace
            )
        if updated is None:
            resp.status = falcon.HTTP_409
            resp.media = {"error": "Knowledge snapshot contains missing or unready files"}
            return

        resp.status = falcon.HTTP_200
        resp.media = {"knowledge_id": knowledge_id, "updated": updated}
        if require_ready or not replace:
            resp.media["matched"] = len(external_ref_ids)
        if not replace:
            resp.media["operation"] = operation

    async def on_get_catalog(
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

        async with self._catalog.session() as files:
            row = await files.catalog(coll_id, source_bucket, source_key, version_id)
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
            raise forbidden()

        view = req.get_param("view") or "content"
        # A delegated reference must match the upload, never a different row's local ID.
        delegated = getattr(user, "read_target", None) is not None
        async with self._catalog.session() as files:
            row = await files.read(collection_id, file_reference, view, delegated)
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
                chunks = await files.passages(row[5], collection_id, row[6], req.get_param("knowledge_id"))
                resp.media = {"passages": list(passages_in_window(
                    row[0], chunks, start, min(end, start+50000)))}
                resp.status = falcon.HTTP_200
                return
            if delegated and not row and view == "status":
                pending = await files.pending(collection_id, file_reference)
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
        removal = getattr(user, "removal_target", None)
        requested_collection = req.get_param("collection_id")
        if mode in ("if_last", "trash") or removal:
            if (
                not removal or removal.action != "trash" or mode != "trash" or not _is_openwebui_actor(user)
                or removal.file_id != file_reference or removal.collection_id != requested_collection
            ):
                resp.status = falcon.HTTP_403
                return
            mode = "soft"
        elif mode not in {"soft", "hard"}:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "mode must be soft or hard"}
            return

        # A general passthrough assertion never authorizes physical deletion.
        if getattr(user, "via_passthrough", False) and not removal:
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
        async with self._catalog.session() as files:
            row = await files.find(file_reference)

        if removal:
            if requested_collection_id is None or requested_collection_id not in (
                await self._permission_checker.resolve_search_scope(user.user_id, requested_collection_id)
            ):
                resp.status = falcon.HTTP_403
                return
            if (
                not row or row[10] != file_reference or row[1] != requested_collection_id
                or row[7] != f"__relrag_refs/openwebui/{file_reference}.json"
            ):
                resp.status = falcon.HTTP_409
                resp.media = {"error": "Managed upload not registered"}
                return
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
            async with self._catalog.session() as files:
                collection_row = await files.classification(requested_collection_id)
            if not collection_row:
                resp.status = falcon.HTTP_404
                resp.media = {"error": "Search Index not found"}
                return
            collection_id = requested_collection_id
            domain = str(collection_row[0])

        action = PermissionAction.DELETE if mode == "hard" else PermissionAction.WRITE
        if not removal and not await self._permission_checker.check(user.user_id, collection_id, action):
            resp.status = falcon.HTTP_403
            resp.media = {"error": "Permission denied"}
            return

        async with self._catalog.session() as files:
            deleted, expiry = await files.delete(
                row, removal, mode, file_reference, collection_id, domain, user.user_id
            )
        if not deleted:
            resp.status = falcon.HTTP_409
            resp.media = {"error": "Knowledge membership changed"}
            return
        resp.status = falcon.HTTP_202 if (mode == "hard" or not row) else falcon.HTTP_200
        resp.media = {"status": "deleted", "mode": mode, "indexed": bool(row)}
        if expiry is not None:
            resp.media.update(mode="trash", expires_at=expiry)

    async def on_post_restore(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, file_reference: str,
    ) -> None:
        user = getattr(req.context, "user", None)
        target = getattr(user, "removal_target", None)
        if (
            user is None or not target or target.action != "restore" or not _is_openwebui_actor(user)
            or target.file_id != file_reference or target.collection_id != req.get_param("collection_id")
        ):
            resp.status = falcon.HTTP_403
            return
        try:
            collection = UUID(target.collection_id)
        except ValueError:
            resp.status = falcon.HTTP_400
            return
        if collection not in await self._permission_checker.resolve_search_scope(user.user_id, collection):
            resp.status = falcon.HTTP_403
            return
        async with self._catalog.session() as files:
            if not await files.restore_membership(collection, file_reference, target.knowledge_id):
                resp.status = falcon.HTTP_404
                return
        resp.media = {"status": "restored", "file_id": file_reference, "knowledge_id": target.knowledge_id}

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

        async with self._catalog.session() as files:
            row, tombstone_ref, tombstone = await files.find_deleted(file_reference)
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

        async with self._catalog.session() as files:
            if not await files.restore(row, tombstone_ref):
                resp.status = falcon.HTTP_409
                return
        resp.status = falcon.HTTP_200
        resp.media = {"status": "restored"}
