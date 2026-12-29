"""PostgreSQL Unit of Work implementation."""

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from types import TracebackType
from uuid import UUID

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection, sql
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from relrag.application.ports.repositories.chunk_repository import ChunkIdentity
from relrag.application.ports.unit_of_work import UnitOfWorkFactory
from relrag.application.use_cases.document.file_chunks import FileProfile
from relrag.application.use_cases.document.load_document import IndexSource, SourceConflict
from relrag.config import get_settings
from relrag.infrastructure.persistence.postgres.chunk_repository import (
    PostgresChunkRepository,
)
from relrag.infrastructure.persistence.postgres.collection_repository import (
    PostgresCollectionRepository,
)
from relrag.infrastructure.persistence.postgres.configuration_repository import (
    PostgresConfigurationRepository,
)
from relrag.infrastructure.persistence.postgres.document_repository import (
    PostgresDocumentRepository,
)
from relrag.infrastructure.persistence.postgres.embedding_batches import SOURCE_SCOPE
from relrag.infrastructure.persistence.postgres.index_state import (
    file_profile,
    record_index,
    reuse_query,
)
from relrag.infrastructure.persistence.postgres.pack_repository import (
    PostgresPackRepository,
)
from relrag.infrastructure.persistence.postgres.permission_repository import (
    PostgresPermissionRepository,
)
from relrag.infrastructure.persistence.postgres.property_repository import (
    PostgresPropertyRepository,
)
from relrag.infrastructure.persistence.postgres.role_repository import (
    PostgresRoleRepository,
)
from relrag.infrastructure.s3_ingestion.reindex_lease import EventClaim


class PostgresUnitOfWork:
    """PostgreSQL Unit of Work - one connection, one transaction."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool
        self._conn: AsyncConnection | None = None
        self._conn_cm: AbstractAsyncContextManager[AsyncConnection] | None = None

    async def __aenter__(self) -> "PostgresUnitOfWork":
        self._conn_cm = self._pool.connection()
        self._conn = await self._conn_cm.__aenter__()
        await register_vector_async(self._conn)
        self._documents = PostgresDocumentRepository(self._conn)
        self._packs = PostgresPackRepository(self._conn)
        self._chunks = PostgresChunkRepository(self._conn)
        self._collections = PostgresCollectionRepository(self._conn)
        self._configurations = PostgresConfigurationRepository(self._conn)
        self._properties = PostgresPropertyRepository(self._conn)
        self._permissions = PostgresPermissionRepository(self._conn)
        self._roles = PostgresRoleRepository(self._conn)
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if exc_type and self._conn:
            await self._conn.rollback()
        if self._conn_cm:
            await self._conn_cm.__aexit__(exc_type, exc_val, exc_tb)

    async def lock_index_target(
        self, collection_id: UUID, source_hash: bytes, pack_id: UUID | None
    ) -> None:
        """Keep the target stable while comparing the snapshot and publishing new vectors."""
        if self._conn is None:
            raise RuntimeError("Index publication requires an active transaction")
        # New uploads have no document row to lock. Serialize by the same global
        # source hash used for deduplication, independently of S3 worker locks.
        await self._conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (f"relrag:index:{source_hash.hex()}",),
        )
        config = await self._conn.execute(
            "SELECT c.id FROM collection col JOIN configuration c ON c.id=col.configuration_id "
            "WHERE col.id=%s AND col.deleted_at IS NULL FOR SHARE OF col, c",
            (collection_id,),
        )
        if not await config.fetchone():
            raise SourceConflict("Collection is no longer available")
        await self._conn.execute(
            "SELECT id FROM document WHERE source_hash=%s AND deleted_at IS NULL FOR UPDATE",
            (source_hash,),
        )
        if pack_id is not None:
            pack = await self._conn.execute(
                "SELECT p.id FROM pack p JOIN pack_collection pc ON pc.pack_id=p.id "
                "WHERE p.id=%s AND p.deleted_at IS NULL AND pc.collection_id=%s FOR SHARE OF p, pc",
                (pack_id, collection_id),
            )
            if not await pack.fetchone():
                raise SourceConflict("Pack is no longer in the collection")

    async def file_profile(self, file_id: UUID, *, lock: bool) -> FileProfile | None:
        if self._conn is None:
            raise RuntimeError("Chunk settings require an active transaction")
        return await file_profile(self._conn, file_id, lock=lock)

    async def reusable_chunks(
        self, source: IndexSource, collection_id: UUID, document_prefix: str
    ) -> dict[str, UUID]:
        """Return only text and row IDs. Vector payloads stay inside PostgreSQL."""
        profile = get_settings()
        if not profile.embedding_model_revision or profile.embedding_document_prefix != document_prefix:
            return {}
        if self._conn is None:
            raise RuntimeError("Vector reuse requires an active transaction")
        query, params = reuse_query(source, collection_id)
        cursor = await self._conn.execute(
            sql.SQL("{}SELECT c.content, c.id FROM verified v JOIN chunk c ON c.pack_id=v.pack_id "
                    "ORDER BY c.position DESC").format(query).as_string(),
            params,
        )
        return dict(await cursor.fetchall())

    async def copy_vectors(
        self, source: IndexSource, collection_id: UUID, pack_id: UUID, copies: list[ChunkIdentity]
    ) -> None:
        """Check the live donor again in the statement that copies its vectors."""
        if self._conn is None:
            raise RuntimeError("Vector reuse requires an active transaction")
        query, params = reuse_query(source, collection_id)
        # create_batch stamps mixed packs. Stamp an empty pack for a 100% hit.
        cursor = await self._conn.execute(
            sql.SQL("""{}, target_pack AS (
                UPDATE pack p SET embedding_space=%(space)s
                WHERE p.id=%(target)s AND (p.embedding_space=%(space)s OR
                      NOT EXISTS (SELECT 1 FROM chunk ch WHERE ch.pack_id=p.id))
                RETURNING id
            )
            INSERT INTO chunk (id, pack_id, content, embedding, position, source_location)
            SELECT gen_random_uuid(), t.id, ch.content, ch.embedding, x.position, x.source_location
            FROM jsonb_to_recordset(%(copies)s) AS x(id uuid, content text, position int, source_location jsonb)
            JOIN chunk ch ON ch.id=x.id AND ch.content=x.content
            JOIN verified v ON v.pack_id=ch.pack_id
            CROSS JOIN target_pack t""").format(query).as_string(),
            {**params, "target": pack_id, "copies": Jsonb([
                {**item._asdict(), "id": str(item.id)} for item in copies
            ])},
        )
        if cursor.rowcount != len(copies):
            raise SourceConflict("Previous upload changed during embedding")

    async def publish_extraction(
        self, source: IndexSource, collection_id: UUID, document_id: UUID, *,
        reindex: bool = False, built: bool = False
    ) -> None:
        """Link a still-live version in the very transaction that writes the validated vectors."""
        if self._conn is None:
            raise RuntimeError("Index publication requires an active transaction")
        cursor = await self._conn.execute(
            sql.SQL("""
            UPDATE logical_file AS lf SET document_id=%s, state='ready',
                extraction=NULL, preview=CASE WHEN %s THEN %s::bytea ELSE lf.preview END, updated_at=now()
            WHERE lf.id=%s AND lf.collection_id=%s
              AND (%s::text IS NULL OR lf.metadata->'OpenWebUI-Knowledge-Ids' ? %s
                   OR lf.metadata->>'OpenWebUI-Knowledge-Id'=%s)
              AND (%s::bytea IS NULL OR {scope}=%s::bytea)
              AND (%s::text IS NULL OR lf.extraction->>'attempt'=%s)
              AND lf.source_version_id=%s AND lf.content_sha256=%s
              AND lf.deleted_at IS NULL AND lf.state=%s AND lf.document_id IS NOT DISTINCT FROM %s::uuid
              AND NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone t
                  WHERE t.external_ref_id=lf.external_ref_id AND t.domain=lf.domain
                    AND t.collection_id=lf.collection_id)
              AND NOT EXISTS (SELECT 1 FROM logical_file newer
                  WHERE newer.collection_id=lf.collection_id AND newer.domain=lf.domain
                    AND newer.external_ref_id=lf.external_ref_id AND newer.created_at > lf.created_at)
            RETURNING lf.id
            """).format(scope=SOURCE_SCOPE).as_string(),
            (document_id, reindex, source.preview, source.file_id, collection_id,
             source.knowledge_id, source.knowledge_id, source.knowledge_id,
             source.checkpoint_scope, source.checkpoint_scope,
             source.ingest_attempt, source.ingest_attempt, source.version,
             source.digest, "ready" if reindex else "pending", document_id if reindex else None),
        )
        if not await cursor.fetchone():
            raise SourceConflict("Source removed or superseded during indexing")
        # A deduplicated upload may reuse an index created by an older parser.
        if built:
            job_id = source.reindex_claim[0] if source.reindex_claim else None
            await record_index(self._conn, source.file_id, job_id)
        if source.ingest_claim is not None:
            # A stale uploader must roll back both dedup hits and newly built vectors.
            await EventClaim(*source.ingest_claim).require_current(self._conn)
        if source.reindex_claim is not None:
            # Commit job success and vectors together. A late worker must roll back
            # even if the next worker has not yet reclaimed the expired lease.
            completed = await self._conn.execute(
                """UPDATE s3_reindex_job SET status=200, finished_at=clock_timestamp()
                   WHERE id=%s AND claimed_at=%s AND status IS NULL
                     AND lease_until > clock_timestamp()
                     AND collection_id=%s AND knowledge_id=%s AND logical_id=%s
                     AND document_id=%s AND source_version_id=%s AND content_sha256=%s
                   RETURNING id""",
                (
                    *source.reindex_claim, collection_id, source.knowledge_id,
                    source.file_id, document_id, source.version, source.digest,
                ),
            )
            if not await completed.fetchone():
                raise SourceConflict("S3 reindex claim expired or was superseded")

    @property
    def documents(self) -> PostgresDocumentRepository:
        return self._documents

    @property
    def packs(self) -> PostgresPackRepository:
        return self._packs

    @property
    def chunks(self) -> PostgresChunkRepository:
        return self._chunks

    @property
    def collections(self) -> PostgresCollectionRepository:
        return self._collections

    @property
    def configurations(self) -> PostgresConfigurationRepository:
        return self._configurations

    @property
    def properties(self) -> PostgresPropertyRepository:
        return self._properties

    @property
    def permissions(self) -> PostgresPermissionRepository:
        return self._permissions

    @property
    def roles(self) -> PostgresRoleRepository:
        return self._roles

    async def commit(self) -> None:
        if self._conn:
            await self._conn.commit()

    async def rollback(self) -> None:
        if self._conn:
            await self._conn.rollback()


def create_uow_factory(pool: AsyncConnectionPool) -> UnitOfWorkFactory:
    """Create UnitOfWork factory (async context manager)."""

    @asynccontextmanager
    async def factory() -> AsyncIterator[PostgresUnitOfWork]:
        uow = PostgresUnitOfWork(pool)
        async with uow:
            try:
                yield uow
                await uow.commit()
            except BaseException:
                await uow.rollback()
                raise

    return factory
