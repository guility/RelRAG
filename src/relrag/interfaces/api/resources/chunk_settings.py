"""Read or change the file profiles of one administrator-delegated knowledge base."""

from uuid import UUID

import falcon.asgi
from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from relrag.application.ports import PermissionChecker
from relrag.application.use_cases.document.file_chunks import GROUPS, MODES, FileProfile
from relrag.interfaces.api.resources.s3_files import _is_openwebui_actor


def _parse(extension: str, body: object) -> dict[str, object] | None:
    if extension not in MODES or not isinstance(body, dict):
        raise falcon.HTTPBadRequest()
    if body == {"mode": "collection"}:
        return None
    mode = body.get("mode")
    allowed = {"mode", "max_tokens"}
    if mode == "headings":
        allowed.add("heading_depth")
    if mode in GROUPS:
        allowed.add("group_size")
    if set(body) != allowed:
        raise falcon.HTTPBadRequest()
    try:
        FileProfile(extension, **body)
    except (TypeError, ValueError) as exc:
        raise falcon.HTTPBadRequest() from exc
    return body


async def _save(
    conn: AsyncConnection, collection: UUID, knowledge: str, extension: str, profile: object
) -> None:
    value = _parse(extension, profile)
    # Publication holds FOR SHARE on this collection. Changing the policy cannot
    # slip between its final profile check and writing the corresponding receipt.
    row = await conn.execute(
        "SELECT id FROM collection WHERE id=%s AND deleted_at IS NULL FOR UPDATE", (collection,)
    )
    if not await row.fetchone():
        raise falcon.HTTPNotFound()
    if value is None:
        await conn.execute(
            "DELETE FROM s3_file_profile WHERE collection_id=%s AND knowledge_id=%s AND file_type=%s",
            (collection, knowledge, extension),
        )
        return
    await conn.execute(
        """INSERT INTO s3_file_profile (collection_id,knowledge_id,file_type,profile)
           VALUES (%s,%s,%s,%s) ON CONFLICT (collection_id,knowledge_id,file_type) DO UPDATE
           SET profile=excluded.profile""",
        (collection, knowledge, extension, Jsonb(value)),
    )


class ChunkSettingsResource:
    def __init__(self, pool: AsyncConnectionPool, permissions: PermissionChecker) -> None:
        self.pool = pool
        self.permissions = permissions

    async def on_post(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, knowledge_id: str
    ) -> None:
        user = getattr(req.context, "user", None)
        if not user or user.user_id == "anonymous":
            raise falcon.HTTPUnauthorized()
        target = user.chunking_target
        if not target or not _is_openwebui_actor(user) or target.knowledge_id != knowledge_id:
            raise falcon.HTTPForbidden()
        try:
            collection = UUID(target.collection_id)
        except ValueError as exc:
            raise falcon.HTTPBadRequest() from exc
        if collection not in await self.permissions.resolve_search_scope(user.user_id, collection):
            raise falcon.HTTPForbidden()
        body = await req.get_media()
        if not isinstance(body, dict) or (body and set(body) != {"profile", "file_type"}):
            raise falcon.HTTPBadRequest()
        async with self.pool.connection() as conn:
            if "profile" in body:
                if not isinstance(body["file_type"], str):
                    raise falcon.HTTPBadRequest()
                await _save(conn, collection, knowledge_id, body["file_type"], body["profile"])
            cur = await conn.execute(
                "SELECT file_type,profile FROM s3_file_profile "
                "WHERE collection_id=%s AND knowledge_id=%s",
                (collection, knowledge_id),
            )
            profiles: dict[str, object] = dict(await cur.fetchall())
        resp.media = {
            "knowledge_id": knowledge_id,
            "collection_id": str(collection),
            "encoding": "cl100k_base",
            "formats": {ext: list(modes) for ext, modes in MODES.items()},
            "group_modes": list(GROUPS),
            "profiles": profiles,
        }
