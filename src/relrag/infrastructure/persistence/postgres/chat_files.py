import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from relrag.application.dto.parsed_document import ParseResult
from relrag.application.ports.chat_files import AttachmentSession


class PostgresChatFiles:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AttachmentSession]:
        async with self.pool.connection() as conn:
            yield _Session(conn)


class _Session:
    def __init__(self, conn: AsyncConnection) -> None:
        self.conn = conn

    async def prepare(
        self, owner: str, file_id: UUID, digest: bytes, parsed: ParseResult
    ) -> tuple[Any, ...] | None:
        row = await (
            await self.conn.execute(
                """INSERT INTO private_chat_file AS f(owner_sub,file_id,digest,content,preview,state)
               VALUES (%s,%s,%s,%s,%s,'pending')
               ON CONFLICT (owner_sub,file_id) DO UPDATE SET state=
                 CASE WHEN f.state='ready' THEN 'ready' ELSE 'pending' END
               WHERE f.digest=EXCLUDED.digest
               RETURNING state,embedding_space,
                         CASE WHEN %s THEN sha256(convert_to(content,'UTF8')) END""",
                (
                    owner,
                    file_id,
                    digest,
                    parsed.text,
                    parsed.preview,
                    parsed.image_source_hash is not None,
                ),
            )
        ).fetchone()
        return row

    async def publish(
        self,
        owner: str,
        file_id: UUID,
        digest: bytes,
        parsed: ParseResult,
        space: str,
        row: tuple[Any, ...],
        chunks: list[str],
        anchors: list[dict[str, object] | None],
        vectors: list[list[float]],
    ) -> bool:
        # A concurrent delete or a completed retry wins. Never recreate
        # a deleted attachment from a late embedding response.
        updated = await self.conn.execute(
            """UPDATE private_chat_file SET state='ready', embedding_space=%s, content=%s, preview=%s
               WHERE owner_sub=%s AND file_id=%s AND digest=%s
                 AND embedding_space IS NOT DISTINCT FROM %s AND state=%s""",
            (space, parsed.text, parsed.preview, owner, file_id, digest, row[1], row[0]),
        )
        if updated.rowcount:
            if row[0] == "ready":
                await self.conn.execute(
                    "DELETE FROM private_chat_chunk WHERE owner_sub=%s AND file_id=%s",
                    (owner, file_id),
                )
            async with self.conn.cursor() as cur:
                await cur.executemany(
                    """INSERT INTO private_chat_chunk
                       (owner_sub,file_id,position,content,location,embedding)
                       VALUES (%s,%s,%s,%s,%s,%s::vector)""",
                    (
                        (
                            owner,
                            file_id,
                            pos,
                            text,
                            Jsonb(anchors[pos]),
                            json.dumps(vectors[pos]),
                        )
                        for pos, text in enumerate(chunks)
                    ),
                )
        return bool(updated.rowcount)

    async def fail(self, owner: str, file_id: UUID, digest: bytes) -> None:
        await self.conn.execute(
            """UPDATE private_chat_file SET state='failed'
               WHERE owner_sub=%s AND file_id=%s AND digest=%s AND state='pending'""",
            (owner, file_id, digest),
        )

    async def state(self, owner: str, file_id: UUID) -> tuple[Any, ...] | None:
        row = await (
            await self.conn.execute(
                "SELECT state,embedding_space FROM private_chat_file WHERE owner_sub=%s AND file_id=%s FOR SHARE",
                (owner, file_id),
            )
        ).fetchone()
        return row

    async def read(self, owner: str, file_id: UUID, view: str) -> tuple[Any, ...] | None:
        row = await (
            await self.conn.execute(
                """SELECT state, CASE WHEN %s THEN content END, CASE WHEN %s THEN preview END,
               preview IS NOT NULL FROM private_chat_file WHERE owner_sub=%s AND file_id=%s""",
                (view in ("content", "passages"), view == "preview", owner, file_id),
            )
        ).fetchone()
        return row

    async def passages(self, owner: str, file_id: UUID) -> list[tuple[Any, ...]]:
        cur = await self.conn.execute(
            """SELECT position,content,location FROM private_chat_chunk
               WHERE owner_sub=%s AND file_id=%s ORDER BY position""",
            (owner, file_id),
        )
        return await cur.fetchall()

    async def nearest(
        self,
        owner: str,
        file_id: UUID,
        vector: list[float],
        dimensions: int,
        limit: int,
        language: str,
        terms: list[str],
    ) -> list[tuple[int, str, dict[str, object] | None, float, float]]:
        # Only tokenize a bounded candidate set from this owner and document.
        # Ranking after the final top-k cut would lose matches in multi-part questions.
        cur = await self.conn.execute(
            """WITH nearest AS (
                   SELECT position,content,location,CASE WHEN vector_dims(embedding)=%s
                       THEN 1-(embedding <=> %s::vector) END AS score
                   FROM private_chat_chunk WHERE owner_sub=%s AND file_id=%s
                   ORDER BY score DESC NULLS FIRST,position LIMIT %s
               )
               SELECT position,content,location,score,
                      ts_rank_cd(to_tsvector(%s::regconfig,content),
                                 websearch_to_tsquery(%s::regconfig,%s))
               FROM nearest ORDER BY score DESC NULLS FIRST,position""",
            (
                dimensions,
                json.dumps(vector),
                owner,
                file_id,
                max(100, 4 * limit),
                language,
                language,
                " OR ".join(terms),
            ),
        )
        rows = await cur.fetchall()
        return rows

    async def delete(self, owner: str, file_id: UUID) -> None:
        await self.conn.execute(
            "DELETE FROM private_chat_file WHERE owner_sub=%s AND file_id=%s", (owner, file_id)
        )
