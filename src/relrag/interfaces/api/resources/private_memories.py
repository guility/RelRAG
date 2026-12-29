"""Subject-scoped memory vectors. Open WebUI retains the original memory text."""

import math
from typing import Annotated

import falcon.asgi
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from relrag.application.ports.private_storage import MemoryConflict, MemoryStore
from relrag.interfaces.api.middleware.auth import RequestUser


def private_owner(req: falcon.asgi.Request) -> str:
    """Only trust the subject of a verified Open WebUI delegation, including via LiteLLM."""
    user: RequestUser | None = getattr(req.context, "user", None)
    if not user or not user.user_id.strip() or user.user_id == "anonymous":
        raise falcon.HTTPUnauthorized()
    if user.actor != "open-webui" or user.issuer != "relrag-obo/open-webui":
        raise falcon.HTTPForbidden()
    return user.user_id


def _cosine_vector(vector: list[float]) -> list[float]:
    # pgvector accumulates squared norms in float32. Reject undefined cosine scores.
    if not 1e-18 <= math.hypot(*vector) <= 1e18:
        raise ValueError("Invalid embedding norm")
    return vector


Vector = Annotated[
    list[float], Field(min_length=1, max_length=16000), AfterValidator(_cosine_vector)
]
MemoryID = Annotated[str, Field(min_length=1, max_length=255, pattern=r"^[^\s\x00]+$")]


class _Payload(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, extra="forbid")


class _Memory(_Payload):
    id: MemoryID
    vector: Vector


class _Update(_Payload):
    items: list[_Memory] = Field(default_factory=list)
    delete_ids: list[MemoryID] = Field(default_factory=list)
    replace_all: bool = False


class _Search(_Payload):
    vector: Vector
    limit: int = Field(default=10, ge=1, le=100)


class PrivateMemoriesResource:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    @staticmethod
    def _conflict(resp: falcon.asgi.Response, error: MemoryConflict) -> None:
        resp.status = falcon.HTTP_409
        resp.media = {"error": str(error), "detail": "Reindex this user's memories with the current model revision."}

    async def on_put(self, req: falcon.asgi.Request, resp: falcon.asgi.Response) -> None:
        owner = private_owner(req)
        try:
            update = _Update.model_validate(await req.get_media())
        except ValidationError as exc:
            raise falcon.HTTPBadRequest(description="Invalid memory update") from exc
        if update.replace_all and "items" not in update.model_fields_set:
            raise falcon.HTTPBadRequest(description="Replacement requires an explicit items list")
        ids = [item.id for item in update.items] + update.delete_ids
        if len(set(ids)) != len(ids):
            raise falcon.HTTPBadRequest(description="Memory IDs must be unique within the update")
        if len({len(item.vector) for item in update.items}) > 1:
            raise falcon.HTTPBadRequest(description="Expected one vector dimension per update")

        try:
            await self.store.update(
                owner, [(item.id, item.vector) for item in update.items], update.delete_ids, update.replace_all
            )
        except MemoryConflict as exc:
            self._conflict(resp, exc)
            return
        resp.media = {"status": True}

    async def on_post_search(self, req: falcon.asgi.Request, resp: falcon.asgi.Response) -> None:
        owner = private_owner(req)
        try:
            query = _Search.model_validate(await req.get_media())
        except ValidationError as exc:
            raise falcon.HTTPBadRequest(description="Invalid memory query") from exc
        try:
            rows = await self.store.search(owner, query.vector, query.limit)
        except MemoryConflict as exc:
            self._conflict(resp, exc)
            return
        resp.media = {"data": [{"id": mid, "score": score} for mid, score in rows]}
