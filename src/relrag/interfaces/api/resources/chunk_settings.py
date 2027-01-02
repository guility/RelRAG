"""Read or change the file profiles of one administrator-delegated knowledge base."""

from uuid import UUID

import falcon.asgi

from relrag.application.ports import PermissionChecker
from relrag.application.ports.private_storage import ProfileStore
from relrag.application.use_cases.document.file_chunks import GROUPS, MODES, FileProfile
from relrag.domain.exceptions import NotFound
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


class ChunkSettingsResource:
    def __init__(self, store: ProfileStore, permissions: PermissionChecker) -> None:
        self.store = store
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
        change = None
        if "profile" in body:
            ext = body["file_type"]
            if not isinstance(ext, str):
                raise falcon.HTTPBadRequest()
            change = (ext, _parse(ext, body["profile"]))
        try:
            profiles = await self.store.profiles(collection, knowledge_id, change)
        except NotFound as exc:
            raise falcon.HTTPNotFound() from exc
        resp.media = {
            "knowledge_id": knowledge_id,
            "collection_id": str(collection),
            "encoding": "cl100k_base",
            "formats": {ext: list(modes) for ext, modes in MODES.items()},
            "group_modes": list(GROUPS),
            "profiles": profiles,
        }
