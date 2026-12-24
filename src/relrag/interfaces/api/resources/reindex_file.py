"""Refresh one live Open WebUI attachment without mutating its S3 identity."""

import base64
import re
from uuid import UUID

import falcon.asgi
from psycopg_pool import AsyncConnectionPool

from relrag.application.ports import PermissionChecker
from relrag.application.use_cases.document.load_document import LoadDocumentUseCase, SourceConflict
from relrag.infrastructure.auth.obo import ReindexTarget
from relrag.infrastructure.s3_ingestion.reindex import enqueue_refresh, find_original, refresh
from relrag.infrastructure.s3_ingestion.worker import MAX_OBJECT_BYTES, WORKER_SUBJECT
from relrag.interfaces.api.resources.s3_files import _is_openwebui_actor


class ReindexFileResource:
    def __init__(
        self, pool: AsyncConnectionPool, permissions: PermissionChecker, loader: LoadDocumentUseCase
    ) -> None:
        self._pool = pool
        self._permissions = permissions
        self._loader = loader

    async def on_post(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, file_reference: str
    ) -> None:
        user = getattr(req.context, "user", None)
        if not user or user.user_id == "anonymous":
            raise falcon.HTTPUnauthorized()
        if not _is_openwebui_actor(user) or not user.reindex_target:
            raise falcon.HTTPForbidden()
        if req.content_length and req.content_length > ((MAX_OBJECT_BYTES + 2) // 3) * 4 + 8192:
            raise falcon.HTTPContentTooLarge()

        body = await req.get_media()
        if not isinstance(body, dict) or not all(isinstance(v, str) and v for v in body.values()):
            raise falcon.HTTPBadRequest()
        mode = body.pop("mode", "full")
        if mode not in ("full", "incremental"):
            raise falcon.HTTPBadRequest()
        try:
            operation_id = UUID(body.pop("operation_id")) if "operation_id" in body else None
        except ValueError as exc:
            raise falcon.HTTPBadRequest() from exc
        fields = set(body) - {"collection_id", "knowledge_id"}
        if len(body) != 3 or fields not in ({"content_sha256"}, {"content_base64"}):
            raise falcon.HTTPBadRequest()
        digest = body.get("content_sha256")
        if (mode == "incremental" or operation_id is not None) and not digest:
            raise falcon.HTTPBadRequest()
        if digest is not None and not re.fullmatch("[A-Fa-f0-9]{64}", digest):
            raise falcon.HTTPBadRequest()
        knowledge = body["knowledge_id"]
        if user.reindex_target != ReindexTarget(body["collection_id"], knowledge, file_reference):
            raise falcon.HTTPForbidden()
        try:
            collection = UUID(body["collection_id"])
        except ValueError as exc:
            raise falcon.HTTPBadRequest() from exc
        scope = await self._permissions.resolve_search_scope(user.user_id, collection)
        if collection not in scope:
            raise falcon.HTTPForbidden()

        original = await find_original(self._pool, collection, knowledge, file_reference)
        if not original:
            raise falcon.HTTPNotFound()
        if not original.ready:
            raise falcon.HTTPConflict(description="Document is not ready")

        unchanged = False
        if digest is not None:
            if bytes.fromhex(digest) != original.digest:
                raise falcon.HTTPConflict(description="Original does not match the indexed version")
            try:
                status, unchanged = await enqueue_refresh(
                    self._pool,
                    collection,
                    knowledge,
                    file_reference,
                    original,
                    operation_id,
                    incremental=mode == "incremental",
                )
            except SourceConflict as exc:
                raise falcon.HTTPConflict(description=str(exc)) from exc
        else:
            # Compatibility with clients deployed before worker-side S3 refresh.
            try:
                data = base64.b64decode(body["content_base64"], validate=True)
            except ValueError as exc:
                raise falcon.HTTPBadRequest() from exc
            if len(data) > MAX_OBJECT_BYTES:
                raise falcon.HTTPContentTooLarge()
            status = await refresh(
                self._loader, WORKER_SUBJECT, collection, knowledge, original, data
            )

        if status != 200:
            description = {
                404: "Original not found",
                409: "Document changed during reindexing",
                413: "Original exceeds the size limit",
                422: "Unable to parse original",
                502: "Could not read the original",
                503: "Document index unavailable",
                504: "Document reindex timed out",
            }.get(status)
            raise falcon.HTTPError(status, description=description)
        resp.media = {
            "status": "ready",
            "knowledge_id": knowledge,
            "file_id": file_reference,
            "document_id": str(original.document_id),
            **({"unchanged": unchanged} if mode == "incremental" else {}),
        }
