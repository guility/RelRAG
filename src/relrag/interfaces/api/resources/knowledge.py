"""HTTP boundary for the independent catalogue and original transfer."""

import asyncio
import hashlib
import hmac
import json
import re
import tempfile
import time
from contextlib import AsyncExitStack, aclosing
from contextvars import ContextVar
from typing import Any
from uuid import UUID

import falcon.asgi

from relrag.application.knowledge import (
    BATCH,
    ROLES,
    Record,
    Rejected,
    base,
    conflict,
    denied,
    etag,
    identifier,
    missing,
    require,
)

_transfers = ContextVar[AsyncExitStack]("knowledge_transfers")
_JSON_LIMIT = 256 * 1024


class TransferApp(falcon.asgi.App[falcon.asgi.Request, falcon.asgi.Response]):
    """Hold the response's shared ACL lock through its final ASGI send."""

    async def __call__(self, scope, receive, send=None):
        if scope["type"] != "http":
            return await super().__call__(scope, receive, send)
        async with AsyncExitStack() as stack:
            token = _transfers.set(stack)
            try:
                await super().__call__(scope, receive, send)
            finally:
                _transfers.reset(token)


def actor(req: falcon.asgi.Request) -> str:
    user = getattr(req.context, "user", None)
    if not user or not user.user_id or user.user_id == "anonymous":
        raise Rejected(401, "UNAUTHORIZED", "Authentication required")
    if getattr(user, "read_target", None):
        raise denied()
    return str(user.user_id)


def _unique(pairs: list[tuple[str, Any]]) -> Record:
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate property")
    return result


def decode(data: bytes) -> Record:
    try:
        obj = json.loads(data, object_pairs_hook=_unique, parse_constant=lambda _: require(False))
    except (ValueError, RecursionError):
        require(False, "Invalid JSON")
    if not isinstance(obj, dict):
        raise Rejected(400, "VALIDATION_ERROR", "Object expected")
    return obj


async def body(req: falcon.asgi.Request, *fields: str) -> Record:
    require((req.content_type or "").partition(";")[0].strip() == "application/json")
    data = await req.stream.read(_JSON_LIMIT + 1)
    require(len(data) <= _JSON_LIMIT)
    obj = decode(data)
    require(obj.keys() == set(fields))
    return obj


def nonblank(value: Any, limit: int = 512) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and bool(value.strip())
        and "\x00" not in value
    )


def command(req: falcon.asgi.Request) -> str:
    return str(identifier(req.get_header("Idempotency-Key")))


class PageCursor:
    """Clients may resume only the same authenticated listing for 15 minutes."""

    def __init__(self, secret: bytes, req: falcon.asgi.Request, state: str = "") -> None:
        self.scope = hmac.digest(
            secret, json.dumps([actor(req), req.path, state]).encode(), "sha256"
        )
        self.after: UUID | None = None
        raw = req.get_param("cursor")
        if raw is not None:
            parts = re.fullmatch(r"([0-9a-f-]{36})\.([0-9]{10})\.([a-f0-9]{64})", raw)
            if not parts:
                raise conflict()
            value, expiry, _ = parts.groups()
            if int(expiry) <= time.time() or not hmac.compare_digest(
                raw, self._encode(value, expiry)
            ):
                raise conflict()
            self.after = identifier(value)

    def _encode(self, value: str, expiry: str) -> str:
        body = f"{value}.{expiry}"
        return f"{body}.{hmac.digest(self.scope, body.encode(), 'sha256').hex()}"

    def page(self, result: Record) -> Record:
        if value := result["next_cursor"]:
            result["next_cursor"] = self._encode(value, str(int(time.time()) + 900))
        return result


def check_size(size: int, limit: int) -> None:
    if size > limit:
        raise Rejected(413, "PAYLOAD_TOO_LARGE", "Original too large")


async def multipart(
    req: falcon.asgi.Request, stream: Any, limit: int, extensions: list[str]
) -> Record:
    if (req.content_type or "").partition(";")[0].strip() != "multipart/form-data":
        raise Rejected(415, "UNSUPPORTED_MEDIA_TYPE", "Expected multipart/form-data")
    check_size(req.content_length or 0, limit + _JSON_LIMIT)
    form = await req.get_media()
    digest = hashlib.sha256()
    seen = set()
    size = 0
    async for part in form:
        require(part.name in {"metadata", "file"} and part.name not in seen)
        seen.add(part.name)
        if part.name == "metadata":
            raw = await part.stream.read(_JSON_LIMIT + 1)
            require(len(raw) <= _JSON_LIMIT)
            data = decode(raw)
        else:
            while chunk := await part.stream.read(256 * 1024):
                size += len(chunk)
                check_size(size, limit)
                digest.update(chunk)
                await asyncio.to_thread(stream.write, chunk)
    require(seen == {"metadata", "file"})
    expected = {"external_id", "source_version", "filename", "media_type", "size_bytes", "sha256"}
    require(data.keys() in (expected, expected | {"previous_version_id", "membership_etag"}))
    require(all(nonblank(v) for k, v in data.items() if k != "size_bytes"))
    require(type(data["size_bytes"]) is int and data["size_bytes"] > 0)
    check_size(data["size_bytes"], limit)
    require(re.fullmatch("[0-9a-f]{64}", data["sha256"]))
    if size != data["size_bytes"] or digest.hexdigest() != data["sha256"]:
        raise Rejected(422, "INTEGRITY_ERROR", "Byte count or digest mismatch")
    filename = data["filename"]
    require(not re.search(r"[/\\\x00-\x1f]", filename))
    if filename.rpartition(".")[2].lower() not in extensions:
        raise Rejected(415, "UNSUPPORTED_MEDIA_TYPE", "Unsupported original")
    stream.seek(0)
    return data


def byte_range(raw: str, size: int) -> tuple[int, int]:
    spec = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", raw)
    if spec and any(spec.groups()):
        left, right = spec.groups()
        start = int(left) if left else max(0, size - int(right))
        end = min(int(right), size - 1) if right and left else size - 1
        if 0 <= start <= end < size:
            return start, end
    raise Rejected(416, "RANGE_NOT_SATISFIABLE", "Invalid byte range")


async def rejected(req: Any, resp: falcon.asgi.Response, ex: Rejected, params: Any) -> None:
    resp.status = ex.status
    resp.media = {"error": {"code": ex.code, "message": str(ex)}}


class KnowledgeResource:
    def __init__(
        self,
        store: Any,
        ingress: Any,
        pool: Any,
        originals: Any,
        extensions: list[str],
        limit: int,
        maximum: int,
        uploads: int,
        downloads: int,
        published: Any,
        cursor_key: bytes,
    ) -> None:
        self.cursor_key = cursor_key
        self.published = published
        self.store = store
        self.ingress = ingress
        self.pool = pool
        self.originals = originals
        self.domain = originals.domain
        self.extensions = extensions
        self.limit = limit
        self.maximum = maximum
        self.slots = asyncio.Semaphore(uploads)
        self.downloads = asyncio.Semaphore(downloads)

    def access(self, req: Any, kb: str, level: str = "viewer", exclusive: bool = False) -> Any:
        return self.store.access(
            self.pool, self.domain, identifier(kb), actor(req), level, exclusive=exclusive
        )

    async def read(self, req: Any, kb: str, level: str = "viewer") -> tuple[Any, Record]:
        return await _transfers.get().enter_async_context(
            self.store.access(
                self.pool, self.domain, identifier(kb), actor(req), level, reading=True
            )
        )

    async def on_get_capabilities(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response
    ) -> None:
        actor(req)
        resp.media = {
            "contract": "RelRAG Compatible API",
            "version": "0.2.0-draft",
            "profiles": ["core", "vector_stores"],
            "extensions": self.extensions,
            "max_file_bytes": self.limit,
            "max_batch_size": BATCH,
        }

    async def on_post(self, req: falcon.asgi.Request, resp: falcon.asgi.Response) -> None:
        data = await body(req, "name")
        require(nonblank(data["name"]))
        async with self.pool.connection() as conn:
            row, created = await self.store.create(
                conn, self.domain, actor(req), command(req), data
            )
        resp.status = 201 if created else 200
        resp.set_header("ETag", etag(row["revision"]))
        resp.media = base(row, actor(req))

    async def on_get(self, req: falcon.asgi.Request, resp: falcon.asgi.Response) -> None:
        cursor = PageCursor(self.cursor_key, req)
        conn = await _transfers.get().enter_async_context(self.pool.connection())
        resp.media = cursor.page(
            await self.store.catalogue(conn, self.domain, actor(req), cursor.after)
        )

    async def on_get_base(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, knowledge_id: str
    ) -> None:
        _, row = await self.read(req, knowledge_id)
        resp.set_header("ETag", etag(row["revision"]))
        resp.media = base(row, actor(req))

    async def on_get_policy(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, knowledge_id: str
    ) -> None:
        _, row = await self.read(req, knowledge_id, "admin")
        resp.set_header("ETag", etag(row["revision"]))
        resp.media = {"grants": row["grants"]}

    async def _change(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, kb: str, data: Record
    ) -> None:
        async with self.access(req, kb, "admin", True) as (conn, row):
            changed = await self.store.change(conn, row, req.get_header("If-Match"), data)
        resp.set_header("ETag", etag(changed["revision"]))
        resp.media = data if "grants" in data else base(changed, actor(req))

    async def on_patch_base(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, knowledge_id: str
    ) -> None:
        data = await body(req, "retention_days")
        days = data["retention_days"]
        require(type(days) is int and 1 <= days <= 3650)
        await self._change(req, resp, knowledge_id, data)

    async def on_put_policy(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, knowledge_id: str
    ) -> None:
        data = await body(req, "grants")
        grants = data["grants"]
        require(isinstance(grants, dict) and "admin" in grants.values())
        require(
            all(
                nonblank(key) and key == key.strip() and role in ROLES
                for key, role in grants.items()
            )
        )
        await self._change(req, resp, knowledge_id, data)

    async def on_put_upload(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        knowledge_id: str,
        operation_id: str,
    ) -> None:
        kb, op = identifier(knowledge_id), identifier(operation_id)
        if self.slots.locked():
            raise Rejected(429, "RATE_LIMITED", "Transfer capacity reached")
        async with (
            self.slots,
            self.ingress.reserve(self.pool, self.domain, actor(req), kb, op) as token,
        ):
            with tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as stream:
                data = await multipart(req, stream, self.limit, self.extensions)
                result, new = await self.ingress.accept(
                    self.pool, self.originals, actor(req), kb, op, token, data, stream, self.maximum
                )
        self._accepted(resp, kb, operation_id, result, new)

    @staticmethod
    def _accepted(resp: Any, kb: str | UUID, op: str, result: Record, new: bool) -> None:
        resp.status = 202 if new else 200
        resp.set_header("Location", f"/v1/knowledge-bases/{kb}/operations/{op}")
        resp.media = result

    async def on_put_reindex(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        knowledge_id: str,
        operation_id: str,
    ) -> None:
        data = await body(req, "file_id", "version_id", "membership_etag")
        async with self.access(req, knowledge_id, "editor") as (conn, row):
            result, new = await self.ingress.reindex(
                conn,
                actor(req),
                row["id"],
                identifier(operation_id),
                identifier(data["file_id"]),
                data,
                self.maximum,
            )
        self._accepted(resp, knowledge_id, operation_id, result, new)

    async def on_get_operation(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        knowledge_id: str,
        operation_id: str,
    ) -> None:
        conn, row = await self.read(req, knowledge_id)
        (item,) = await self.store.operations(
            conn, row["id"], actor(req), [identifier(operation_id)]
        )
        if "state" not in item:
            raise missing()
        resp.media = item

    async def on_post_batch(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, knowledge_id: str
    ) -> None:
        raw = (await body(req, "operation_ids"))["operation_ids"]
        require(isinstance(raw, list) and 1 <= len(raw) <= BATCH)
        ids = [identifier(key) for key in raw]
        require(len(ids) == len(set(ids)))
        conn, row = await self.read(req, knowledge_id)
        resp.media = {"items": await self.store.operations(conn, row["id"], actor(req), ids)}

    async def on_get_files(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, knowledge_id: str
    ) -> None:
        state = req.get_param("state", default="attached")
        require(state in ("attached", "retained"))
        conn, row = await self.read(
            req, knowledge_id, "editor" if state == "retained" else "viewer"
        )
        cursor = PageCursor(self.cursor_key, req, state)
        resp.media = cursor.page(await self.store.files(conn, row, actor(req), state, cursor.after))

    async def on_get_file(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, knowledge_id: str, file_id: str
    ) -> None:
        conn, row = await self.read(req, knowledge_id)
        resp.media = await self.store.files(conn, row, actor(req), file=identifier(file_id))
        resp.set_header("ETag", resp.media["etag"])

    async def _revise(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        kb: str,
        file: str,
        action: str,
        data: Record,
    ) -> None:
        if "source_knowledge_id" in data:
            identifier(data["source_knowledge_id"])
            require(data["source_knowledge_id"] != kb)
        async with self.access(req, kb, "editor", action == "detach") as (conn, row):
            key = f"{kb}/{command(req)}"
            resp.media = await self.store.revise(
                conn,
                self.domain,
                actor(req),
                row["id"],
                identifier(file),
                key,
                action,
                data,
                req.get_header("If-Match"),
                self.maximum,
            )
        resp.set_header("ETag", resp.media["etag"])

    async def on_put_file(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, knowledge_id: str, file_id: str
    ) -> None:
        data = await body(req, "source_knowledge_id", "version_id")
        await self._revise(req, resp, knowledge_id, file_id, "attach", data)

    async def on_delete_file(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, knowledge_id: str, file_id: str
    ) -> None:
        await self._revise(req, resp, knowledge_id, file_id, "detach", {})

    async def on_post_restore(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, knowledge_id: str, file_id: str
    ) -> None:
        await self._revise(
            req, resp, knowledge_id, file_id, "restore", await body(req, "deletion_id")
        )

    async def on_get_original(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        knowledge_id: str,
        file_id: str,
        version_id: str,
    ) -> None:
        if self.downloads.locked():
            raise Rejected(429, "RATE_LIMITED", "Download capacity reached")
        await _transfers.get().enter_async_context(self.downloads)
        conn, row = await self.read(req, knowledge_id)
        original = await self.store.original(
            conn, row["id"], identifier(file_id), identifier(version_id)
        )
        size = original["size_bytes"]
        tag = etag(original["sha256"])
        resp.set_header("ETag", tag)
        resp.set_header("Accept-Ranges", "bytes")
        resp.set_header("X-Content-Type-Options", "nosniff")
        if req.get_header("If-None-Match") in (tag, "*"):
            resp.status = 304
            return
        requested = req.get_header("Range")
        start, end = 0, size - 1
        if requested is not None:
            resp.set_header("Content-Range", f"bytes */{size}")
            start, end = byte_range(requested, size)
            resp.set_header("Content-Range", f"bytes {start}-{end}/{size}")
            resp.status = 206
        resp.content_type = "application/octet-stream"
        resp.set_header("Content-Disposition", "attachment")
        stream = await self.originals.open_range(original["object_key"], start, end)
        await _transfers.get().enter_async_context(aclosing(stream))
        resp.set_stream(stream, end - start + 1)

    async def on_get_element(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        knowledge_id: str,
        file_id: str,
        version_id: str,
        element_id: str,
    ) -> None:
        _, row = await self.read(req, knowledge_id)
        resp.media = await self.published.element(
            row, identifier(file_id), identifier(version_id), identifier(element_id)
        )

    async def search(
        self,
        req: falcon.asgi.Request,
        collection: UUID,
        payload: Record,
        filters: Record | None,
        limit: int,
        vector: bool = False,
    ) -> Record | None:
        if not await self.published.managed(collection):
            return None
        # Match both the collection and the explicit scope. Legacy signed read
        # targets cannot be replayed against the independent API.
        _, row = await _transfers.get().enter_async_context(
            self.store.access(
                self.published.pool, self.domain, collection, actor(req), reading=True
            )
        )
        if not filters or filters.keys() - {"knowledge_id", "external_ref_id"}:
            raise Rejected(400, "VALIDATION_ERROR", "Expected knowledge scope")
        require(
            filters.get("knowledge_id") == {"eq": str(collection)}, "Expected exact knowledge_id"
        )
        file = filters.get("external_ref_id")
        if file is not None:
            require(isinstance(file, dict) and file.keys() == {"eq"} and nonblank(file["eq"]))
            file = file["eq"]
        allowed = {"retrieval_mode", "use_query_instruction", "ef_search", "trigram_rerank_limit"}
        if vector:
            require("allow_managed" not in payload)
            options = (payload.get("ranking_options") or {}).get("relrag", {})
        else:
            allowed.update(
                {
                    "query",
                    "filters",
                    "limit",
                    "fusion",
                    "vector_weight",
                    "fts_weight",
                    "trigram_weight",
                    "candidate_limit",
                }
            )
            options = payload
        require(options.keys() <= allowed)
        rerank = options.get("trigram_rerank_limit", 0)
        require(type(rerank) is int and 0 <= rerank <= 1000)
        page: Record = await self.published.execute(
            row, payload["query"], file, limit, options, vector
        )
        return page


def register(app: TransferApp, resource: KnowledgeResource) -> None:
    root = "/v1/knowledge-bases"
    kb = root + "/{knowledge_id}"
    file = kb + "/files/{file_id}"
    version = file + "/versions/{version_id}"
    app.add_error_handler(Rejected, rejected)
    app.add_route(root, resource)
    for suffix, path in {
        "capabilities": "/v1/capabilities",
        "base": kb,
        "policy": kb + "/permissions",
        "upload": kb + "/uploads/{operation_id}",
        "operation": kb + "/operations/{operation_id}",
        "batch": kb + "/operations/statuses",
        "reindex": kb + "/reindex/{operation_id}",
        "files": kb + "/files",
        "file": file,
        "restore": file + "/restore",
        "original": version + "/original",
        "element": version + "/elements/{element_id}",
    }.items():
        app.add_route(path, resource, suffix=suffix)
