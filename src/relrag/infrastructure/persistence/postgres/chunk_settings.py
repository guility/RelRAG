"""Serialize chunk profile changes against publication of new files."""

from uuid import UUID

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from relrag.application.ports.private_storage import ProfileChange
from relrag.domain.exceptions import NotFound


async def _save(
    conn: AsyncConnection, collection: UUID, knowledge: str, extension: str, value: dict[str, object] | None
) -> None:
    # Publication holds FOR SHARE on this collection. Changing the policy cannot
    # slip between its final profile check and writing the corresponding receipt.
    row = await conn.execute(
        "SELECT id FROM collection WHERE id=%s AND deleted_at IS NULL FOR UPDATE", (collection,)
    )
    if not await row.fetchone():
        raise NotFound("Collection not found")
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


class PostgresProfileStore:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def profiles(
        self, collection: UUID, knowledge: str, change: ProfileChange | None
    ) -> dict[str, object]:
        async with self.pool.connection() as conn:
            if change:
                await _save(conn, collection, knowledge, *change)
            cur = await conn.execute(
                "SELECT file_type,profile FROM s3_file_profile "
                "WHERE collection_id=%s AND knowledge_id=%s", (collection, knowledge)
            )
            return dict(await cur.fetchall())
