"""PostgreSQL pack repository implementation."""

from uuid import UUID

from psycopg import AsyncConnection

from relrag.config import get_settings
from relrag.domain.entities import Pack
from relrag.domain.exceptions import EmbeddingSpaceMismatch


class PostgresPackRepository:
    """Pack repository implementation."""

    def __init__(self, conn: AsyncConnection) -> None:
        self._conn = conn

    async def get_by_id(self, pack_id: UUID, include_deleted: bool = False) -> Pack | None:
        """Get pack by id."""
        cur = await self._conn.execute(
            """SELECT id, document_id, created_at, updated_at, deleted_at
               FROM pack WHERE id = %s AND (%s OR deleted_at IS NULL)""",
            (pack_id, include_deleted),
        )
        r = await cur.fetchone()
        if not r:
            return None
        return Pack(
            id=r[0],
            document_id=r[1],
            created_at=r[2],
            updated_at=r[3],
            deleted_at=r[4],
        )

    async def list(
        self,
        *,
        document_id: UUID | None = None,
        collection_id: UUID | None = None,
        cursor: str | None = None,
        limit: int = 20,
        include_deleted: bool = False,
    ) -> tuple[list[Pack], str | None]:
        """List packs with optional filters."""
        cur = await self._conn.execute(
            """SELECT p.id, p.document_id, p.created_at, p.updated_at, p.deleted_at
               FROM pack p
               WHERE (%(include_deleted)s OR p.deleted_at IS NULL)
                 AND (%(document_id)s::uuid IS NULL OR p.document_id = %(document_id)s)
                 AND (%(collection_id)s::uuid IS NULL OR EXISTS (
                     SELECT 1 FROM pack_collection pc
                     WHERE pc.pack_id = p.id AND pc.collection_id = %(collection_id)s
                 ))
                 AND (%(cursor)s::uuid IS NULL OR p.id > %(cursor)s)
               ORDER BY p.id LIMIT %(limit)s""",
            {
                "include_deleted": include_deleted,
                "document_id": document_id,
                "collection_id": collection_id,
                "cursor": UUID(cursor) if cursor else None,
                "limit": limit + 1,
            },
            # Let the planner remove unused filters for each document and collection scope.
            prepare=False,
        )
        rows = await cur.fetchall()
        packs = [
            Pack(
                id=r[0],
                document_id=r[1],
                created_at=r[2],
                updated_at=r[3],
                deleted_at=r[4],
            )
            for r in rows[:limit]
        ]
        next_cursor = str(rows[limit][0]) if len(rows) > limit else None
        return packs, next_cursor

    async def create(self, pack: Pack) -> Pack:
        """Create pack."""
        await self._conn.execute(
            "INSERT INTO pack (id, document_id, created_at, updated_at, deleted_at) "
            "VALUES (%s, %s, %s, %s, %s)",
            (
                pack.id,
                pack.document_id,
                pack.created_at,
                pack.updated_at,
                pack.deleted_at,
            ),
        )
        return pack

    async def update(self, pack: Pack) -> None:
        """Update pack."""
        await self._conn.execute(
            "UPDATE pack SET updated_at=%s, deleted_at=%s WHERE id=%s",
            (pack.updated_at, pack.deleted_at, pack.id),
        )

    async def soft_delete(self, pack_id: UUID) -> None:
        """Soft delete pack."""
        await self._conn.execute(
            "UPDATE pack SET deleted_at = NOW() WHERE id = %s",
            (pack_id,),
        )

    async def hard_delete(self, pack_id: UUID) -> None:
        """Hard delete pack."""
        await self._conn.execute("DELETE FROM pack WHERE id = %s", (pack_id,))

    async def add_to_collection(self, pack_id: UUID, collection_id: UUID) -> None:
        """Do not link a duplicate upload to vectors produced by a different model."""
        profile = get_settings()
        current = await self._conn.execute(
            """SELECT p.id FROM pack p
               WHERE p.id=%s AND (p.embedding_space=%s OR (
                   p.embedding_space IS NULL AND %s AND EXISTS (
                       SELECT 1 FROM pack_collection pc
                       JOIN collection col ON col.id=pc.collection_id
                       JOIN configuration cfg ON cfg.id=col.configuration_id
                       WHERE pc.pack_id=p.id AND cfg.embedding_model=%s AND cfg.embedding_dimensions=%s
                   )
               )) FOR SHARE OF p""",
            (pack_id, profile.embedding_space, profile.accept_legacy_embeddings,
             profile.embedding_model, profile.embedding_dimensions),
        )
        if not await current.fetchone():
            raise EmbeddingSpaceMismatch()
        await self._conn.execute(
            "INSERT INTO pack_collection (pack_id, collection_id) VALUES (%s, %s) "
            "ON CONFLICT DO NOTHING",
            (pack_id, collection_id),
        )
