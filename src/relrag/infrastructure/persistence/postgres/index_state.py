"""Check the published index in PostgreSQL without transferring vectors or opening S3."""

import json
from uuid import UUID

from psycopg import AsyncConnection, sql

from relrag.application.use_cases.document.file_chunks import FileProfile
from relrag.application.use_cases.document.load_document import IndexSource
from relrag.config import get_settings

# Only a single managed membership owns the pack's chunking policy. Resolve both
# original upload metadata and the single-member representation after reconciliation.
_PROFILE = sql.SQL("""
    SELECT jsonb_build_array('cl100k-v1', mp.file_type, mp.profile)
    FROM s3_file_profile mp
    WHERE mp.collection_id=lf.collection_id
      AND lf.metadata->>'OpenWebUI-File-Id'=lf.external_ref_id
      AND strpos(lf.display_name,'.')>0 AND lower(split_part(lf.display_name,'.',-1))=mp.file_type
      AND coalesce(lf.metadata->'OpenWebUI-Knowledge-Ids',
                   jsonb_build_array(lf.metadata->'OpenWebUI-Knowledge-Id'))
          =jsonb_build_array(mp.knowledge_id)
""")


async def file_profile(
    conn: AsyncConnection, file_id: UUID, *, lock: bool
) -> FileProfile | None:
    query = sql.SQL("""
        SELECT ({profile}), EXISTS (
            SELECT 1 FROM logical_file other
            WHERE other.document_id=lf.document_id AND other.id<>lf.id
              AND other.deleted_at IS NULL
        )
        FROM logical_file lf WHERE lf.id=%s AND lf.deleted_at IS NULL
    """).format(profile=_PROFILE)
    if lock:
        query += sql.SQL(" FOR UPDATE OF lf")
    cursor = await conn.execute(query.as_string(), (file_id,))
    row = await cursor.fetchone()
    if not row or not row[0]:
        return None
    if row[1]:
        from relrag.application.use_cases.document.load_document import SourceConflict
        raise SourceConflict("Cannot change an index shared by multiple live references")
    return FileProfile(row[0][1], **row[0][2])


# Use the identical expression at publication and validation. Include the ordered
# payload so missing, replaced and damaged rows cannot pass a count-only check.
_FINGERPRINT = sql.SQL("""
    SELECT sha256(convert_to((jsonb_build_array(
        %(format)s::jsonb, %(provider)s::text, %(model)s::text, %(dims)s::integer,
        lf.collection_id, lf.external_ref_id, lf.source_version_id, lf.content_sha256,
        lf.blob_key, lf.display_name, b.content_type, d.id, d.source_hash,
        sha256(convert_to(d.content, 'UTF8')), p.id,
        c.embedding_model, c.embedding_dimensions, c.chunking_strategy,
        c.chunk_size, c.chunk_overlap, parts.signature || coalesce(sha256(lf.preview), ''::bytea)
    ) || coalesce(({profile}), '[]'::jsonb))::text, 'UTF8'))
    FROM document d
    JOIN pack p ON p.document_id=d.id AND p.deleted_at IS NULL
    JOIN pack_collection pc ON pc.pack_id=p.id
    JOIN collection col ON col.id=pc.collection_id AND col.deleted_at IS NULL
    JOIN configuration c ON c.id=col.configuration_id
    JOIN s3_blob b ON b.domain=lf.domain AND b.blob_key=lf.blob_key
    CROSS JOIN LATERAL (
        SELECT string_agg(sha256(convert_to(jsonb_build_array(
                   ch.id, ch.position, ch.content, ch.source_location,
                   sha256(vector_send(ch.embedding))
               )::text, 'UTF8')), ''::bytea ORDER BY ch.position) AS signature
        FROM chunk ch WHERE ch.pack_id=p.id
        HAVING count(*) > 0 AND min(ch.position)=0 AND max(ch.position)=count(*)-1
           AND count(DISTINCT ch.position)=count(*)
           AND bool_and(ch.embedding IS NOT NULL AND vector_dims(ch.embedding)=c.embedding_dimensions
                        AND ch.source_location IS NOT NULL)
    ) parts
    WHERE d.id=lf.document_id AND d.deleted_at IS NULL AND col.id=lf.collection_id
      AND (p.embedding_space=%(space)s OR (p.embedding_space IS NULL AND %(legacy)s
           AND c.embedding_model=%(model)s))
      AND lf.state='ready' AND lf.deleted_at IS NULL
    ORDER BY p.id LIMIT 1
""").format(profile=_PROFILE)


def _params(file_id: UUID) -> dict[str, object]:
    settings = get_settings()
    return {
        "file": file_id,
        "format": json.dumps(settings.parser_version),
        "provider": settings.embedding_provider,
        # Keep valid pre-upgrade fingerprints unchanged until the operator pins a profile.
        "model": settings.embedding_model if settings.accept_legacy_embeddings else settings.embedding_space,
        "space": settings.embedding_space,
        "legacy": settings.accept_legacy_embeddings,
        "dims": settings.embedding_dimensions,
    }


async def record_index(conn: AsyncConnection, file_id: UUID, job_id: int | None = None) -> None:
    await conn.execute(
        sql.SQL("""UPDATE logical_file lf SET index_fingerprint=({fingerprint}),
                index_operation_id=(SELECT operation_id FROM s3_reindex_job WHERE id=%(job)s)
            WHERE lf.id=%(file)s""").format(fingerprint=_FINGERPRINT).as_string(),
        {**_params(file_id), "job": job_id},
    )


async def index_receipt(
    conn: AsyncConnection, file_id: UUID, version: str, digest: bytes, knowledge: str
) -> tuple[bool, UUID | None]:
    cursor = await conn.execute(
        sql.SQL("""SELECT lf.index_fingerprint=({fingerprint}), lf.index_operation_id
            FROM logical_file lf
            WHERE lf.id=%(file)s AND lf.source_version_id=%(version)s
              AND lf.content_sha256=%(digest)s AND lf.index_fingerprint IS NOT NULL
              AND (lf.metadata->'OpenWebUI-Knowledge-Ids' ? %(kb)s
                   OR lf.metadata->>'OpenWebUI-Knowledge-Id'=%(kb)s)""").format(fingerprint=_FINGERPRINT).as_string(),
        {**_params(file_id), "version": version, "digest": digest, "kb": knowledge},
    )
    row = await cursor.fetchone()
    return (row[0] is True, row[1]) if row else (False, None)


def reuse_query(source: IndexSource, collection_id: UUID) -> tuple[sql.Composed, dict[str, object]]:
    """Shared by discovery and copy. Admit only two live manifests in one explicit scope."""
    params = {
        **_params(source.file_id), "collection": collection_id,
        "version": source.version, "digest": source.digest,
    }
    # Bound the expensive fingerprint check to one pack. Keep both memberships
    # stable for the transaction, never across the remote embedding request.
    return sql.SQL("""
        WITH candidate AS MATERIALIZED (
            SELECT lf.*, p.id AS pack_id
            FROM logical_file incoming
            JOIN logical_file lf ON lf.collection_id=incoming.collection_id
                AND lf.domain=incoming.domain AND lf.source_bucket=incoming.source_bucket
                AND lf.display_name=incoming.display_name AND lf.created_at<=incoming.created_at
                AND lf.metadata->'OpenWebUI-User-Id'=incoming.metadata->'OpenWebUI-User-Id'
            JOIN pack p ON p.document_id=lf.document_id AND p.deleted_at IS NULL
            JOIN pack_collection pc ON pc.pack_id=p.id AND pc.collection_id=lf.collection_id
            WHERE incoming.id=%(file)s AND incoming.collection_id=%(collection)s
              AND incoming.source_version_id=%(version)s AND incoming.content_sha256=%(digest)s
              AND incoming.deleted_at IS NULL AND incoming.state='pending' AND incoming.document_id IS NULL
              AND incoming.source_key='__relrag_refs/openwebui/' || incoming.external_ref_id || '.json'
              AND incoming.metadata->>'OpenWebUI-File-Id'=incoming.external_ref_id
              AND jsonb_typeof(incoming.metadata->'OpenWebUI-User-Id')='string'
              AND btrim(incoming.metadata->>'OpenWebUI-User-Id')<>''
              AND jsonb_typeof(incoming.metadata->'OpenWebUI-Knowledge-Id')='string'
              AND btrim(incoming.metadata->>'OpenWebUI-Knowledge-Id')<>''
              AND NOT incoming.metadata ? 'OpenWebUI-Knowledge-Ids'
              AND lf.source_key='__relrag_refs/openwebui/' || lf.external_ref_id || '.json'
              AND lf.metadata->>'OpenWebUI-File-Id'=lf.external_ref_id
              AND NOT (lf.metadata ? 'OpenWebUI-Knowledge-Ids' AND lf.metadata ? 'OpenWebUI-Knowledge-Id')
              AND coalesce(lf.metadata->'OpenWebUI-Knowledge-Ids',
                         jsonb_build_array(lf.metadata->'OpenWebUI-Knowledge-Id'))
                  =jsonb_build_array(incoming.metadata->'OpenWebUI-Knowledge-Id')
              AND lf.deleted_at IS NULL AND lf.state='ready' AND lf.index_fingerprint IS NOT NULL
              AND lf.content_sha256<>incoming.content_sha256 AND p.embedding_space=%(space)s
              AND NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone t
                  WHERE t.collection_id=lf.collection_id AND t.domain=lf.domain
                  AND t.external_ref_id IN (lf.external_ref_id, incoming.external_ref_id))
            ORDER BY lf.created_at DESC, lf.id, p.id LIMIT 1 FOR SHARE OF lf, incoming
        ), verified AS MATERIALIZED (
            SELECT lf.pack_id FROM candidate lf WHERE lf.index_fingerprint=({fingerprint})
        )
    """).format(fingerprint=_FINGERPRINT), params
