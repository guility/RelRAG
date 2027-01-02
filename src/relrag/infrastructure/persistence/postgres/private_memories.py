"""PostgreSQL memory vectors. Each read and mutation is scoped to the owner."""

import json

from psycopg_pool import AsyncConnectionPool

from relrag.application.ports.private_storage import MemoryConflict, MemoryItem


class PostgresMemoryStore:
    def __init__(self, pool: AsyncConnectionPool, space: str, legacy: bool) -> None:
        self._pool = pool
        self._space = space
        self._legacy = legacy

    async def update(
        self, owner: str, items: list[MemoryItem], delete_ids: list[str], replace_all: bool
    ) -> None:
        async with self._pool.connection() as conn, conn.transaction():
            # Serialize even the first insert with a concurrent replacement of an empty set.
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                ("private_memory:" + owner,),
            )
            if replace_all:
                await conn.execute("DELETE FROM private_memory WHERE owner_sub = %s", (owner,))
            elif items:
                cursor = await conn.execute(
                    "SELECT vector_dims(embedding) FROM private_memory WHERE owner_sub = %s "
                    "AND (vector_dims(embedding)<>%s OR NOT coalesce(embedding_space=%s,%s)) LIMIT 1",
                    (owner, len(items[0][1]), self._space, self._legacy),
                )
                existing = await cursor.fetchone()
                if existing and existing[0] == len(items[0][1]):
                    raise MemoryConflict("embedding_space_mismatch")
                if existing:
                    raise MemoryConflict("dimension_mismatch")
            if delete_ids and not replace_all:
                await conn.execute(
                    "DELETE FROM private_memory WHERE owner_sub = %s AND memory_id = ANY(%s)",
                    (owner, delete_ids),
                )
            if items:
                async with conn.cursor() as cursor:
                    await cursor.executemany(
                        "INSERT INTO private_memory (owner_sub, memory_id, embedding, embedding_space) "
                        "VALUES (%s, %s, %s::vector, %s) ON CONFLICT (owner_sub, memory_id) "
                        "DO UPDATE SET embedding=EXCLUDED.embedding, embedding_space=EXCLUDED.embedding_space",
                        [(owner, item_id, json.dumps(vector), self._space) for item_id, vector in items],
                    )

    async def search(self, owner: str, vector: list[float], limit: int) -> list[tuple[str, float]]:
        async with self._pool.connection() as conn:
            # Check dimensions in the same snapshot as ranking, even during reindexing.
            cursor = await conn.execute(
                "SELECT memory_id, CASE WHEN vector_dims(embedding) = %s "
                "AND coalesce(embedding_space=%s,%s) THEN 1 - (embedding <=> %s::vector) END AS score, "
                "coalesce(embedding_space=%s,%s) AS compatible "
                "FROM private_memory WHERE owner_sub = %s "
                "ORDER BY score DESC NULLS FIRST, memory_id LIMIT %s",
                (len(vector), self._space, self._legacy, json.dumps(vector),
                 self._space, self._legacy, owner, limit),
            )
            rows = await cursor.fetchall()
        if rows and not rows[0][2]:
            raise MemoryConflict("embedding_space_mismatch")
        if rows and rows[0][1] is None:
            raise MemoryConflict("dimension_mismatch")
        return [(mid, score) for mid, score, _ in rows]
