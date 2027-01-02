"""Resume a single interrupted upload or refresh. No staged rows are searchable."""

import hashlib
import json
import struct
from uuid import UUID

from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from relrag.application.index_timing import transaction_time
from relrag.application.use_cases.document.load_document import IndexSource, SourceConflict
from relrag.application.use_cases.embedding_validation import validate_embedding_batch
from relrag.config import get_settings
from relrag.domain.entities import Configuration

# Also checked by publication. No owner, KB, source key or content in the progress table.
SOURCE_SCOPE = sql.SQL("""sha256(convert_to(jsonb_build_array(
    lf.domain, lf.collection_id, lf.source_bucket, lf.source_key, lf.external_ref_id,
    lf.metadata, lf.source_version_id, lf.content_sha256, lf.document_id, lf.display_name,
    lf.blob_key
)::text,'UTF8'))""")

_UPLOAD = sql.SQL("""
    JOIN s3_event_inbox j ON j.domain=lf.domain AND j.bucket=lf.source_bucket
      AND j.object_path=lf.source_key AND j.state='processing'
      AND j.next_attempt_at>clock_timestamp()
      AND lf.state='pending' AND lf.document_id IS NULL
""")
_REFRESH = sql.SQL("""
    JOIN s3_reindex_job j ON j.logical_id=lf.id AND j.domain=lf.domain
      AND j.collection_id=lf.collection_id AND j.external_ref_id=lf.external_ref_id
      AND j.source_version_id=lf.source_version_id AND j.content_sha256=lf.content_sha256
      AND j.document_id=lf.document_id AND j.document_id=%(document)s
      AND j.knowledge_id=%(knowledge)s AND j.status IS NULL AND lf.state='ready'
      AND j.lease_until>clock_timestamp()
""")
_ACTIVE = sql.SQL("""
    WHERE j.id=%(job)s AND j.claimed_at=%(claimed)s AND lf.id=%(file)s
      AND lf.collection_id=%(collection)s AND lf.source_version_id=%(version)s
      AND lf.content_sha256=%(digest)s AND lf.deleted_at IS NULL
      AND lf.source_key='__relrag_refs/openwebui/' || lf.external_ref_id || '.json'
      AND lf.metadata->>'OpenWebUI-File-Id'=lf.external_ref_id
      AND jsonb_typeof(lf.metadata->'OpenWebUI-User-Id')='string'
      AND btrim(lf.metadata->>'OpenWebUI-User-Id')<>''
      AND NOT (lf.metadata ? 'OpenWebUI-Knowledge-Ids' AND lf.metadata ? 'OpenWebUI-Knowledge-Id')
      AND coalesce(lf.metadata->'OpenWebUI-Knowledge-Ids',
                   jsonb_build_array(lf.metadata->'OpenWebUI-Knowledge-Id'))
          ? coalesce(%(knowledge)s::text,
                    nullif(btrim(lf.metadata->>'OpenWebUI-Knowledge-Id'),''))
      AND NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone t
          WHERE t.external_ref_id=lf.external_ref_id AND t.domain=lf.domain AND t.collection_id=lf.collection_id)
    FOR SHARE OF j, lf
""")


class PostgresEmbeddingBatches:
    """A single job attempt. No connection is held during an embedding request."""

    def __init__(
        self, pool: AsyncConnectionPool, source: IndexSource, collection_id: UUID,
        subject: str, config: Configuration,
    ) -> None:
        self._pool = pool
        self.scope: bytes | None = None
        self.reused = 0
        self._saved: dict[int, tuple[bytes, bytes, bytes]] = {}
        self._dims = config.embedding_dimensions
        self._row = struct.Struct(f"!{self._dims}f")
        self._source = source
        self._profile = (subject, str(config.id), config.chunking_strategy.value,
                         config.chunk_size, config.chunk_overlap, config.embedding_model, self._dims)
        self._params: dict[str, object] = {
            "file": source.file_id, "collection": collection_id, "version": source.version,
            "digest": source.digest, "document": source.document_id, "knowledge": source.knowledge_id,
        }

    async def prepare(self) -> bool:
        settings = get_settings()
        src = self._source
        claim = src.ingest_claim or src.reindex_claim
        if (not claim or not settings.embedding_model_revision or settings.embedding_provider != "openai"
                or settings.embedding_dimensions != self._dims):
            return False
        event = src.ingest_claim is not None
        self._params.update(job=claim[0], claimed=claim[1], event=claim[0] if event else None,
                            refresh=None if event else claim[0])
        # Persist across a new lease on this exact job, never across jobs.
        self._active = sql.SQL("""WITH active AS MATERIALIZED (
            SELECT {scope} AS scope FROM logical_file lf
            {job} {active}
        )""").format(scope=SOURCE_SCOPE, job=_UPLOAD if event else _REFRESH, active=_ACTIVE)
        async with transaction_time("checkpoint_read"), self._pool.connection() as conn:
            cursor = await conn.execute(
                sql.SQL("""{active}
                SELECT a.scope,b.batch_start,b.input_hash,b.payload,b.checksum
                FROM active a LEFT JOIN s3_embedding_batch b ON b.logical_id=%(file)s
                  AND b.event_id IS NOT DISTINCT FROM %(event)s::bigint
                  AND b.reindex_id IS NOT DISTINCT FROM %(refresh)s::bigint
                  AND b.scope=a.scope AND b.expires_at>clock_timestamp()""").format(active=self._active).as_string(),
                self._params,
            )
            rows = await cursor.fetchall()
        if not rows:
            return False
        self.scope = rows[0][0]
        self._saved = {i: (key, payload, checksum) for _, i, key, payload, checksum in rows if i is not None}
        self._profile_key = (settings.parser_version, settings.embedding_space, self._profile,
                             str(src.file_id), self.scope.hex(), event, claim[0])
        return True

    def _key(self, offset: int, texts: list[str]) -> bytes:
        return hashlib.sha256(json.dumps((self._profile_key, offset, texts), ensure_ascii=False).encode()).digest()

    def restore(self, offset: int, texts: list[str]) -> list[list[float]] | None:
        saved = self._saved.pop(offset, None)
        if saved is None:
            return None
        key, payload, checksum = saved
        if (key != self._key(offset, texts) or len(payload) != len(texts) * self._row.size
                or hashlib.sha256(key + payload).digest() != checksum):
            return None
        self.reused += len(texts)
        return [list(row) for row in self._row.iter_unpack(payload)]

    async def confirm(self, offset: int, texts: list[str], vectors: list[list[float]]) -> None:
        validate_embedding_batch(vectors, expected_count=len(texts), expected_dimensions=self._dims)
        # pgvector stores float32. A fixed binary format avoids pickles, decimal
        # round trips and a second copy of the text in the database.
        payload = b"".join(self._row.pack(*row) for row in vectors)
        key = self._key(offset, texts)
        async with transaction_time("checkpoint_write"), self._pool.connection() as conn:
            cursor = await conn.execute(
                sql.SQL("""{active}
                INSERT INTO s3_embedding_batch
                    (logical_id,event_id,reindex_id,batch_start,scope,input_hash,payload,checksum,expires_at)
                SELECT %(file)s,%(event)s,%(refresh)s,%(start)s,scope,%(input)s,%(payload)s,%(checksum)s,
                       clock_timestamp()+interval '1 hour'
                FROM active WHERE scope=%(scope)s
                ON CONFLICT (logical_id,event_id,reindex_id,batch_start) DO UPDATE
                  SET scope=EXCLUDED.scope,input_hash=EXCLUDED.input_hash,payload=EXCLUDED.payload,
                      checksum=EXCLUDED.checksum,expires_at=EXCLUDED.expires_at""").format(active=self._active).as_string(),
                {**self._params, "start": offset, "scope": self.scope, "input": key,
                 "payload": payload, "checksum": hashlib.sha256(key + payload).digest()},
            )
            if cursor.rowcount != 1:
                raise SourceConflict("Source changed or claim expired before batch confirmation")
