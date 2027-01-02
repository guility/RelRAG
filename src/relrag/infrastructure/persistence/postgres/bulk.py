"""Build the ANN and lexical indexes after COPY, away from the shared live index.

A PostgreSQL inheritance child is visible to every existing chunk query from
commit, including exact scans, scoped retrieval, receipts and deletes. Only
the opt-in 1024-D loader writes here. No indexes on the parent are removed.
"""

import asyncio
import logging
from time import perf_counter

from pgvector import Vector
from psycopg import AsyncConnection, sql
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from relrag.application.dto.document_dto import DocumentOutput
from relrag.application.use_cases.document.load_document import Prepare
from relrag.config import get_settings
from relrag.domain.entities import Chunk
from relrag.domain.exceptions import EmbeddingSpaceMismatch
from relrag.infrastructure.persistence.postgres.unit_of_work import PostgresUnitOfWork

log = logging.getLogger(__name__)
MAX_ROWS = 30000
MAX_SEGMENTS = 16


async def _segment(conn: AsyncConnection, count: int) -> sql.Identifier:
    await conn.execute("SELECT pg_advisory_xact_lock(hashtext('relrag:chunk_load'))")
    cursor = await conn.execute(
        "SELECT id,sealed FROM chunk_load ORDER BY id DESC LIMIT 1 FOR UPDATE"
    )
    latest = await cursor.fetchone()
    if latest and latest[1] and latest[0] >= MAX_SEGMENTS:
        return sql.Identifier("chunk")
    if not latest or latest[1]:
        cursor = await conn.execute("INSERT INTO chunk_load DEFAULT VALUES RETURNING id")
        number = (await cursor.fetchall())[0][0]
        table = sql.Identifier(f"chunk_load_{number}")
        await conn.execute(
            sql.SQL("""
            CREATE TABLE {} (
                PRIMARY KEY (id), FOREIGN KEY (pack_id) REFERENCES pack(id) ON DELETE CASCADE,
                CHECK (vector_dims(embedding)=1024)
            ) INHERITS (chunk)""")
            .format(table)
            .as_string()
        )
        await conn.execute(
            sql.SQL("CREATE INDEX ON {} (pack_id,position)").format(table).as_string()
        )
    else:
        number = latest[0]
        table = sql.Identifier(f"chunk_load_{number}")
    await conn.execute(
        """UPDATE chunk_load SET rows_written=rows_written+%s,touched=clock_timestamp(),
                          sealed=(rows_written+%s >= %s) WHERE id=%s""",
        (count, count, MAX_ROWS, number),
    )
    return table


async def copy_chunks(conn: AsyncConnection, chunks: list[Chunk]) -> None:
    packs = list({c.pack_id for c in chunks})
    check = await conn.execute(
        "UPDATE pack p SET embedding_space=%s WHERE p.id=ANY(%s) "
        "AND NOT EXISTS (SELECT 1 FROM chunk c WHERE c.pack_id=p.id)",
        (get_settings().embedding_space, packs),
    )
    if check.rowcount != len(packs):
        raise EmbeddingSpaceMismatch()
    table = await _segment(conn, len(chunks))
    query = sql.SQL(
        "COPY {} (id, pack_id, content, embedding, position, source_location) "
        "FROM STDIN (FORMAT BINARY)"
    ).format(table)
    async with conn.cursor() as cur, cur.copy(query) as stream:
        stream.set_types(["uuid", "uuid", "text", "vector", "int4", "jsonb"])
        for c in chunks:
            await stream.write_row(
                (
                    c.id,
                    c.pack_id,
                    c.content,
                    Vector(c.embedding),
                    c.position,
                    Jsonb(c.source_location) if c.source_location is not None else None,
                )
            )


async def publish(pool: AsyncConnectionPool, requests: list[Prepare]) -> list[DocumentOutput]:
    started = perf_counter()
    async with PostgresUnitOfWork(pool) as uow:
        prepared = [await prepare(uow) for prepare in requests]
        chunks = [chunk for rows, _ in prepared for chunk in rows]
        if chunks:
            if uow._conn is None:
                raise RuntimeError("Missing publication transaction")
            await copy_chunks(uow._conn, chunks)
        # An expired claim, failed receipt or changed source rolls back the entire group.
        results = [await finish() for _, finish in prepared]
        await uow.commit()
    log.info(
        "bulk_commit documents=%d chunks=%d ms=%.1f",
        len(requests),
        len(chunks),
        (perf_counter() - started) * 1000,
    )
    return results


async def build_next(pool: AsyncConnectionPool) -> bool:
    async with pool.connection() as conn:
        row = await (
            await conn.execute("""
            SELECT id FROM chunk_load WHERE NOT indexed AND
               (sealed OR (rows_written>0 AND touched < now()-interval '15 seconds'))
            ORDER BY id LIMIT 1 FOR UPDATE SKIP LOCKED""")
        ).fetchone()
        if not row:
            return False
        number = row[0]
        await conn.execute("UPDATE chunk_load SET sealed=true WHERE id=%s", (number,))
    started = perf_counter()
    table = sql.Identifier(f"chunk_load_{number}")
    async with pool.connection() as conn:
        # Serialize builders only. Ingestion can rotate to the next child.
        cur = await conn.execute("SELECT pg_try_advisory_xact_lock(92048,%s)", (number,))
        if not (await cur.fetchall())[0][0]:
            return False
        if not await (
            await conn.execute("SELECT id FROM chunk_load WHERE id=%s AND NOT indexed", (number,))
        ).fetchone():
            return False
        await conn.execute("SET LOCAL max_parallel_maintenance_workers=0")
        await conn.execute("SET LOCAL maintenance_work_mem='128MB'")
        await conn.execute("SET LOCAL lock_timeout='3s'")
        await conn.execute(
            sql.SQL("""
            CREATE INDEX ON {} USING hnsw ((embedding::vector(1024)) vector_cosine_ops)
            WITH (m=16,ef_construction=64) WHERE vector_dims(embedding)=1024""")
            .format(table)
            .as_string()
        )
        for config in ("simple", "russian", "english"):
            await conn.execute(
                sql.SQL("CREATE INDEX ON {} USING gin (to_tsvector({},content))")
                .format(table, sql.Literal(config))
                .as_string()
            )
        await conn.execute(
            sql.SQL("CREATE INDEX ON {} USING gin (content gin_trgm_ops)").format(table).as_string()
        )
        await conn.execute(sql.SQL("ANALYZE {}").format(table).as_string())
        await conn.execute("UPDATE chunk_load SET indexed=true WHERE id=%s", (number,))
    log.info("bulk_index segment=%d seconds=%.2f", number, perf_counter() - started)
    return True


async def build_indexes(pool: AsyncConnectionPool) -> None:
    while True:
        try:
            if await build_next(pool):
                continue
        except Exception:
            log.exception("Bulk index build interrupted, retrying")
            await asyncio.sleep(30)
        await asyncio.sleep(3)
