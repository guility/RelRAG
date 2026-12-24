"""Subject-scoped memory vectors. Open WebUI retains the original memory text."""

import json
import math
from typing import Annotated

import falcon.asgi
from psycopg_pool import AsyncConnectionPool
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from relrag.config import Settings, get_settings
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
    def __init__(self, pool: AsyncConnectionPool, *, settings: Settings | None = None) -> None:
        self._pool = pool
        profile = settings or get_settings()
        self._space = profile.memory_space
        self._legacy = not profile.embedding_model_revision

    @staticmethod
    def _mismatch(resp: falcon.asgi.Response) -> None:
        resp.status = falcon.HTTP_409
        resp.media = {
            "error": "embedding_space_mismatch",
            "detail": "Reindex this user's memories with the current model revision.",
        }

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

        async with self._pool.connection() as conn, conn.transaction():
            # Serialize even the first insert with a concurrent replacement of an empty set.
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                ("private_memory:" + owner,),
            )
            if update.replace_all:
                await conn.execute("DELETE FROM private_memory WHERE owner_sub = %s", (owner,))
            elif update.items:
                cursor = await conn.execute(
                    "SELECT vector_dims(embedding) FROM private_memory WHERE owner_sub = %s "
                    "AND (vector_dims(embedding)<>%s OR NOT coalesce(embedding_space=%s,%s)) LIMIT 1",
                    (owner, len(update.items[0].vector), self._space, self._legacy),
                )
                existing = await cursor.fetchone()
                if existing and existing[0] == len(update.items[0].vector):
                    self._mismatch(resp)
                    return
                if existing:
                    resp.status = falcon.HTTP_409
                    resp.media = {"error": "dimension_mismatch"}
                    return
            if update.delete_ids and not update.replace_all:
                await conn.execute(
                    "DELETE FROM private_memory WHERE owner_sub = %s AND memory_id = ANY(%s)",
                    (owner, update.delete_ids),
                )
            if update.items:
                async with conn.cursor() as cursor:
                    await cursor.executemany(
                        "INSERT INTO private_memory (owner_sub, memory_id, embedding, embedding_space) "
                        "VALUES (%s, %s, %s::vector, %s) ON CONFLICT (owner_sub, memory_id) "
                        "DO UPDATE SET embedding=EXCLUDED.embedding, embedding_space=EXCLUDED.embedding_space",
                        [(owner, item.id, json.dumps(item.vector), self._space) for item in update.items],
                    )
        resp.media = {"status": True}

    async def on_post_search(self, req: falcon.asgi.Request, resp: falcon.asgi.Response) -> None:
        owner = private_owner(req)
        try:
            query = _Search.model_validate(await req.get_media())
        except ValidationError as exc:
            raise falcon.HTTPBadRequest(description="Invalid memory query") from exc
        async with self._pool.connection() as conn:
            # Check dimensions in the same snapshot as ranking, even during reindexing.
            cursor = await conn.execute(
                "SELECT memory_id, CASE WHEN vector_dims(embedding) = %s "
                "AND coalesce(embedding_space=%s,%s) THEN 1 - (embedding <=> %s::vector) END AS score, "
                "coalesce(embedding_space=%s,%s) AS compatible "
                "FROM private_memory WHERE owner_sub = %s "
                "ORDER BY score DESC NULLS FIRST, memory_id LIMIT %s",
                (len(query.vector), self._space, self._legacy, json.dumps(query.vector),
                 self._space, self._legacy, owner, query.limit),
            )
            rows = await cursor.fetchall()
        if rows and not rows[0][2]:
            self._mismatch(resp)
            return
        if rows and rows[0][1] is None:
            resp.status = falcon.HTTP_409
            resp.media = {"error": "dimension_mismatch"}
            return
        resp.media = {"data": [{"id": mid, "score": score} for mid, score, _ in rows]}
