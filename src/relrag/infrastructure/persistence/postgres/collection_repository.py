"""PostgreSQL collection repository implementation."""

from __future__ import annotations

import builtins
from uuid import UUID

from psycopg import AsyncConnection

from relrag.domain.entities import Collection


class PostgresCollectionRepository:
    """Collection repository implementation."""

    def __init__(self, conn: AsyncConnection) -> None:
        self._conn = conn

    async def get_by_id(
        self, collection_id: UUID, include_deleted: bool = False
    ) -> Collection | None:
        """Get collection by id."""
        cur = await self._conn.execute(
            """SELECT id, configuration_id, created_at, updated_at, deleted_at, name
               FROM collection WHERE id = %s AND (%s OR deleted_at IS NULL)""",
            (collection_id, include_deleted),
        )
        r = await cur.fetchone()
        if not r:
            return None
        return Collection(
            id=r[0],
            configuration_id=r[1],
            created_at=r[2],
            updated_at=r[3],
            deleted_at=r[4],
            name=r[5],
        )

    async def get_search_classification(self, collection_id: UUID) -> str | None:
        """Return the active Search Index classification, if it exists."""
        cur = await self._conn.execute(
            "SELECT classification FROM collection WHERE id = %s AND deleted_at IS NULL",
            (collection_id,),
        )
        row = await cur.fetchone()
        return str(row[0]) if row else None

    async def list_public_search_indexes(self) -> list[UUID]:
        """List active public indexes, readable to any authenticated principal."""
        cur = await self._conn.execute(
            "SELECT id FROM collection WHERE classification = 'public' AND deleted_at IS NULL ORDER BY id"
        )
        return [row[0] for row in await cur.fetchall()]

    async def list(
        self,
        *,
        cursor: str | None = None,
        limit: int = 20,
        include_deleted: bool = False,
    ) -> tuple[list[Collection], str | None]:
        """List collections with cursor pagination."""
        cur = await self._conn.execute(
            """SELECT id, configuration_id, created_at, updated_at, deleted_at, name
               FROM collection
               WHERE (%(include_deleted)s OR deleted_at IS NULL)
                 AND (%(cursor)s::uuid IS NULL OR id > %(cursor)s)
               ORDER BY id LIMIT %(limit)s""",
            {
                "include_deleted": include_deleted,
                "cursor": UUID(cursor) if cursor else None,
                "limit": limit + 1,
            },
            # Plan each page with its cursor so PostgreSQL can use an index range scan.
            prepare=False,
        )
        rows = await cur.fetchall()
        colls = [
            Collection(
                id=r[0],
                configuration_id=r[1],
                created_at=r[2],
                updated_at=r[3],
                deleted_at=r[4],
                name=r[5],
            )
            for r in rows[:limit]
        ]
        next_cursor = str(rows[limit][0]) if len(rows) > limit else None
        return colls, next_cursor

    async def list_by_subject(
        self,
        subject: str,
        *,
        cursor: str | None = None,
        limit: int = 20,
    ) -> tuple[builtins.list[Collection], str | None]:
        """List collections where subject has permission, with cursor pagination."""
        cur = await self._conn.execute(
            """SELECT DISTINCT c.id, c.configuration_id, c.created_at, c.updated_at, c.deleted_at, c.name
               FROM collection c JOIN permission p ON p.collection_id = c.id
               WHERE c.deleted_at IS NULL AND p.subject = %(subject)s
                 AND (%(cursor)s::uuid IS NULL OR c.id > %(cursor)s)
               ORDER BY c.id LIMIT %(limit)s""",
            {
                "subject": subject,
                "cursor": UUID(cursor) if cursor else None,
                "limit": limit + 1,
            },
            prepare=False,
        )
        rows = await cur.fetchall()
        colls = [
            Collection(
                id=r[0],
                configuration_id=r[1],
                created_at=r[2],
                updated_at=r[3],
                deleted_at=r[4],
                name=r[5],
            )
            for r in rows[:limit]
        ]
        next_cursor = str(rows[limit][0]) if len(rows) > limit else None
        return colls, next_cursor

    async def create(self, collection: Collection) -> Collection:
        """Create collection."""
        await self._conn.execute(
            "INSERT INTO collection (id, configuration_id, created_at, updated_at, deleted_at, name) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (
                collection.id,
                collection.configuration_id,
                collection.created_at,
                collection.updated_at,
                collection.deleted_at,
                collection.name,
            ),
        )
        return collection

    async def update(self, collection: Collection) -> None:
        """Update collection."""
        await self._conn.execute(
            "UPDATE collection SET configuration_id=%s, updated_at=%s, name=%s WHERE id=%s",
            (collection.configuration_id, collection.updated_at, collection.name, collection.id),
        )

    async def soft_delete(self, collection_id: UUID) -> None:
        """Soft delete collection."""
        await self._conn.execute(
            "UPDATE collection SET deleted_at = NOW() WHERE id = %s",
            (collection_id,),
        )

    async def hard_delete(self, collection_id: UUID) -> None:
        """Hard delete collection."""
        await self._conn.execute(
            "DELETE FROM collection WHERE id = %s",
            (collection_id,),
        )
