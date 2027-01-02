"""Queue identity only. The domain worker already owns the canonical S3 reader."""

import asyncio
import hashlib
import hmac
import logging
from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

from botocore.exceptions import ClientError, ConnectTimeoutError, ReadTimeoutError
from psycopg_pool import AsyncConnectionPool

from relrag.application.dto.document_dto import DocumentCreateInput
from relrag.application.index_timing import IndexTiming, indexing_operation, measure
from relrag.application.ports.reindex import Original as Original
from relrag.application.use_cases.document.load_document import (
    IndexSource,
    LoadDocumentUseCase,
    SourceConflict,
)
from relrag.domain.exceptions import PermissionDenied
from relrag.infrastructure.document_parsers.registry import parse_file
from relrag.infrastructure.document_parsers.vision import VisionUnavailable
from relrag.infrastructure.embedding.openai_provider import EmbeddingsUnavailable
from relrag.infrastructure.persistence.postgres.index_state import index_receipt
from relrag.infrastructure.s3_ingestion.reindex_lease import (
    MAX_ATTEMPTS,
    Claim,
    claim_next,
    while_claimed,
)

if TYPE_CHECKING:
    from relrag.infrastructure.s3_ingestion.worker import S3IngestionWorker

log = logging.getLogger(__name__)


class PostgresReindexStore:
    def __init__(self, pool: AsyncConnectionPool, loader: LoadDocumentUseCase, subject: str, max_bytes: int) -> None:
        self.pool = pool
        self.loader = loader
        self.subject = subject
        self.max_bytes = max_bytes

    async def original(self, collection: UUID, knowledge: str, reference: str) -> Original | None:
        return await find_original(self.pool, collection, knowledge, reference)

    async def enqueue(self, collection: UUID, knowledge: str, reference: str, original: Original, operation_id: UUID | None, *, incremental: bool) -> tuple[int, bool]:
        return await enqueue_refresh(self.pool, collection, knowledge, reference, original, operation_id, incremental=incremental)

    async def publish(self, collection: UUID, knowledge: str, original: Original, data: bytes) -> int:
        return await refresh(self.loader, self.subject, collection, knowledge, original, data)


async def find_original(
    pool: AsyncConnectionPool, collection: UUID, knowledge: str, reference: str
) -> Original | None:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """SELECT lf.id, lf.display_name, lf.source_version_id, lf.content_sha256,
                      lf.state, d.id, d.source_hash, lf.blob_key, b.content_type
               FROM logical_file lf
               LEFT JOIN document d ON d.id=lf.document_id AND d.deleted_at IS NULL
               LEFT JOIN s3_blob b ON b.domain=lf.domain AND b.blob_key=lf.blob_key
               WHERE lf.collection_id=%s AND lf.external_ref_id=%s
                 AND lf.source_key=%s AND lf.deleted_at IS NULL
                 AND lf.state IN ('ready', 'pending', 'failed')
                 AND (lf.metadata->'OpenWebUI-Knowledge-Ids' ? %s
                      OR lf.metadata->>'OpenWebUI-Knowledge-Id'=%s)
                 AND NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone t
                     WHERE t.external_ref_id=lf.external_ref_id AND t.domain=lf.domain
                       AND t.collection_id=lf.collection_id)
               ORDER BY lf.created_at DESC LIMIT 1""",
            (
                collection,
                reference,
                f"__relrag_refs/openwebui/{reference}.json",
                knowledge,
                knowledge,
            ),
        )
        row = await cursor.fetchone()
    return Original(*row) if row else None


async def refresh(
    loader: LoadDocumentUseCase,
    subject: str,
    collection: UUID,
    knowledge: str,
    original: Original,
    data: bytes,
    *,
    claim: tuple[int, datetime] | None = None,
) -> int:
    if hashlib.sha256(data).digest() != original.digest:
        return 409
    try:
        with measure("parse"):
            parsed = await asyncio.to_thread(parse_file, data, original.name, original.mime)
        if not parsed.text.strip() or not parsed.source_segments:
            return 422
    except VisionUnavailable:
        return 503
    except (ValueError, OSError):
        return 422
    try:
        await loader.execute(
            subject,
            DocumentCreateInput(
                collection_id=collection,
                content=parsed.text,
                source_segments=parsed.source_segments,
                source_hash=original.source_hash,
                properties={
                    key: (value, kind.value) for key, (value, kind) in parsed.properties.items()
                },
            ),
            reindex=True,
            source=IndexSource(
                original.logical_id,
                original.version,
                original.digest,
                parsed.preview,
                knowledge_id=knowledge,
                managed=True,
                document_id=original.document_id,
                reindex_claim=claim,
            ),
        )
    except SourceConflict:
        return 409
    except PermissionDenied:
        return 403
    except (ValueError, EmbeddingsUnavailable):
        return 503
    return 200


async def enqueue_refresh(
    pool: AsyncConnectionPool,
    collection: UUID,
    knowledge: str,
    reference: str,
    original: Original,
    operation_id: UUID | None = None,
    *,
    incremental: bool = False,
) -> tuple[int, bool]:
    """Return (status, unchanged) including after a transport retry."""
    with indexing_operation("reindex_request", operation_id) as timing:
        result = await _submit(
            pool, collection, knowledge, reference, original, operation_id, incremental, timing
        )
        timing.status = result[0]
        return result


async def _submit(
    pool: AsyncConnectionPool,
    collection: UUID,
    knowledge: str,
    reference: str,
    original: Original,
    operation_id: UUID | None,
    incremental: bool,
    timing: IndexTiming,
) -> tuple[int, bool]:
    verify = incremental or operation_id is not None
    identity = (original.logical_id, original.version, original.digest, knowledge)
    async with pool.connection() as conn:
        if verify:
            # Publication updates this row before completing the job. Use a fresh
            # statement snapshot after waiting for that lock and hold it through
            # INSERT so a concurrent retry cannot miss both job and receipt.
            await conn.execute(
                "SELECT id FROM logical_file WHERE id=%s FOR UPDATE", (original.logical_id,)
            )
            current, published_by = await index_receipt(conn, *identity)
            if current and operation_id is not None and published_by == operation_id:
                timing.reuse_ratio = 1.0
                return 200, False  # This operation already updated the file.
            if current and incremental:
                timing.reuse_ratio = 1.0
                return 200, True
        cursor = await conn.execute(
            """INSERT INTO s3_reindex_job
                    (domain, collection_id, knowledge_id, external_ref_id, logical_id,
                     source_version_id, content_sha256, document_id, operation_id)
               SELECT domain, collection_id, %s, external_ref_id, id,
                      source_version_id, content_sha256, document_id, %s
               FROM logical_file
               WHERE id=%s AND collection_id=%s AND external_ref_id=%s AND state='ready'
                 AND source_version_id=%s AND content_sha256=%s AND document_id=%s
               ON CONFLICT (logical_id, knowledge_id, source_version_id, content_sha256, document_id)
                 WHERE status IS NULL DO UPDATE SET logical_id=EXCLUDED.logical_id
                 WHERE EXCLUDED.operation_id IS NULL OR s3_reindex_job.operation_id=EXCLUDED.operation_id
               RETURNING id, clock_timestamp()""",
            (
                knowledge,
                operation_id,
                original.logical_id,
                collection,
                reference,
                original.version,
                original.digest,
                original.document_id,
            ),
        )
        row = await cursor.fetchone()
    if not row:
        return 409, False
    timing.job_id = row[0]
    status = await _wait_for_refresh(pool, row[0], timing, row[1] if len(row) > 1 else None)
    if status == 200 and verify:
        # A rolling update may leave the worker on a different model or parser.
        async with pool.connection() as conn:
            current, published_by = await index_receipt(conn, *identity)
        if not current or (operation_id is not None and published_by != operation_id):
            raise SourceConflict("Published index does not match the current profile or operation")
    return status, False


async def _wait_for_refresh(
    pool: AsyncConnectionPool, job_id: int, timing: IndexTiming, queued_at: datetime | None
) -> int:
    # The caller has a 900s deadline. A lost connection does not cancel a claimed job.
    try:
        async with asyncio.timeout(870):
            while True:
                async with pool.connection() as conn:
                    cursor = await conn.execute(
                        "SELECT status, claimed_at FROM s3_reindex_job WHERE id=%s", (job_id,)
                    )
                    result = await cursor.fetchone()
                if result is None:
                    return 503
                if queued_at is not None and result[1] is not None:
                    timing.queue(queued_at, result[1])
                    queued_at = None
                if result[0] is not None:
                    return int(result[0])
                await asyncio.sleep(0.5)
    except TimeoutError:
        return 504


async def _refresh_claim(worker: "S3IngestionWorker", subject: str, job: Claim) -> int:
    with indexing_operation("reindex", job.operation_id or job.id, attempt=job.attempts) as timing:
        timing.job_id = job.id
        timing.status = await _refresh_source(worker, subject, job)
        return timing.status


async def _refresh_source(worker: "S3IngestionWorker", subject: str, job: Claim) -> int:
    # Metadata may have changed while the request waited in the queue.
    source = await find_original(worker.pool, worker.collection_id, job.knowledge, job.reference)
    if (
        not source
        or not source.ready
        or (source.logical_id, source.version, source.digest, source.document_id)
        != (job.logical, job.version, job.digest, job.document)
        or source.source_hash != hmac.digest(worker.domain.dedup_secret, job.digest, "sha256")
    ):
        return 409
    try:
        data, _ = await asyncio.to_thread(worker._read_canonical_blob, source.key)
    except ValueError:
        return 413
    return await refresh(
        worker.load_document,
        subject,
        worker.collection_id,
        job.knowledge,
        source,
        data,
        claim=(job.id, job.claimed_at),
    )


async def process_refresh(worker: "S3IngestionWorker", subject: str) -> bool:
    """Return whether a job was claimed. Only abandoned claims get another attempt."""
    job = await claim_next(worker.pool, worker.domain.name, worker.collection_id)
    if not job:
        return False

    status: int | None
    try:
        if job.attempts > MAX_ATTEMPTS:
            status = 504
        else:
            async with asyncio.timeout(840):
                status = await while_claimed(worker.pool, job, _refresh_claim(worker, subject, job))
                if status is None:
                    return True
    except (TimeoutError, ConnectTimeoutError, ReadTimeoutError):
        status = 504
    except ClientError as exc:
        status = 404 if exc.response["Error"]["Code"] in ("404", "NoSuchKey") else 502
    except Exception:
        log.error("Could not refresh S3 reindex job %s", job.id)
        status = 502

    async with worker.pool.connection() as conn:
        # Success was already committed with the published vectors.
        if status != 200:
            await conn.execute(
                """UPDATE s3_reindex_job SET status=%s, finished_at=clock_timestamp()
                   WHERE id=%s AND claimed_at=%s AND status IS NULL
                     AND lease_until > clock_timestamp()""",
                (status, job.id, job.claimed_at),
            )
        await conn.execute(
            "DELETE FROM s3_reindex_job WHERE finished_at < now() - interval '1 day'"
        )
    return True
