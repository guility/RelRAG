"""S3 event processing, domain-scoped blob deduplication, and indexing."""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
from collections import defaultdict
from collections.abc import Coroutine
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError
from psycopg import AsyncConnection
from psycopg.sql import SQL
from psycopg_pool import AsyncConnectionPool

from relrag.application.dto.document_dto import DocumentCreateInput
from relrag.application.index_timing import indexing_operation, measure
from relrag.application.use_cases.document.load_document import IndexSource, LoadDocumentUseCase
from relrag.config import get_settings
from relrag.domain.value_objects import PropertyType
from relrag.infrastructure.document_parsers.registry import parse_file
from relrag.infrastructure.persistence.postgres.bulk import build_indexes
from relrag.infrastructure.s3_ingestion import hints
from relrag.infrastructure.s3_ingestion.config import S3DomainConfig
from relrag.infrastructure.s3_ingestion.extraction import lock_blob, restore, stage
from relrag.infrastructure.s3_ingestion.knowledge_trash import expire_files
from relrag.infrastructure.s3_ingestion.polling import poll_interval, poll_versions
from relrag.infrastructure.s3_ingestion.registration import register_manifests
from relrag.infrastructure.s3_ingestion.reindex import process_refresh
from relrag.infrastructure.s3_ingestion.reindex_lease import ACTIVE_EVENT, EventClaim, while_claimed
from relrag.infrastructure.s3_ingestion.write_buffer import (
    DiskBuffer,
    PublicationWindow,
    scoped_upload,
)

log = logging.getLogger(__name__)
WORKER_SUBJECT = "relrag-s3-ingestion-worker"
MAX_ATTEMPTS = 8
RETRY_BASE_SECONDS = 5
RETRY_MAX_SECONDS = 300
MAX_OBJECT_BYTES = int(os.getenv("RELRAG_S3_MAX_OBJECT_MB", "100")) * 1024 * 1024


def _make_client(domain: S3DomainConfig) -> Any:
    return boto3.client(
        "s3",
        endpoint_url=domain.endpoint_url,
        aws_access_key_id=domain.access_key,
        aws_secret_access_key=domain.secret_key,
        region_name="us-east-1",
        config=BotoConfig(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def _pending_key(value: object, reference: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(
        rf"pending/openwebui/{re.escape(reference)}/[0-9a-f]{{32}}", value
    ):
        raise ValueError("Invalid pending manifest key")
    return value


def _client_error_code(exc: ClientError) -> str:
    return str(exc.response.get("Error", {}).get("Code", ""))


async def _finish_blob_io(operation: Coroutine[Any, Any, Any]) -> None:
    # Cancelling to_thread does not stop the SDK call. Keep the transaction
    # lock until the mutation finishes, even when the consumer is cancelled.
    task = asyncio.create_task(operation)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


class S3IngestionWorker:
    """Consume durable inbox rows for one physical S3 domain."""

    poll_interval: int | None = None
    write_buffer: DiskBuffer | None = None
    bulk_enabled = False

    def __init__(
        self,
        pool: AsyncConnectionPool,
        domain: S3DomainConfig,
        load_document: LoadDocumentUseCase,
    ) -> None:
        self.pool = pool
        self.domain = domain
        self.s3 = _make_client(domain)
        self.load_document = load_document
        self.collection_id = UUID(domain.collection_id)
        self.reconcile_interval = int(os.getenv("RELRAG_S3_RECONCILE_INTERVAL_SECONDS", "3600"))
        self.poll_interval = poll_interval()
        knowledge = os.getenv("RELRAG_BUFFERED_KNOWLEDGE_ID")
        if knowledge and domain.name == "public" and self.poll_interval is not None:
            settings = get_settings()
            self.wake = asyncio.Event()
            self.bulk_enabled = os.getenv("RELRAG_CLINICAL_BULK") == "1"
            self.write_buffer = DiskBuffer(
                Path("/var/lib/relrag/write-buffer"), str(UUID(knowledge)),
                settings.embedding_space, settings.embedding_dimensions,
            )

    async def run(self) -> None:
        await asyncio.to_thread(self._verify_buckets)
        await self._ensure_worker_permission()
        # A large refresh must not stall regular uploads, restores or deletions.
        async with asyncio.TaskGroup() as tasks:
            if self.poll_interval is not None:
                tasks.create_task(poll_versions(self, self.poll_interval))
            if self.bulk_enabled:
                tasks.create_task(hints.listen(self))
                tasks.create_task(self._bulk_loop())
                tasks.create_task(build_indexes(self.pool))
            tasks.create_task(self._refresh_loop())
            tasks.create_task(register_manifests(self))
            tasks.create_task(self._consume_events())

    async def _bulk_loop(self) -> None:
        while True:
            self.wake.clear()
            events = await self._claim_events(limit=4, bulk=True)
            if not events:
                try:
                    async with asyncio.timeout(1):
                        await self.wake.wait()
                    await asyncio.sleep(0.08)
                except TimeoutError:
                    pass
                continue
            token = hints.active.set(True)
            try:
                async with asyncio.TaskGroup() as group:
                    for event in events:
                        group.create_task(self._run_claimed(event))
            finally:
                hints.active.reset(token)

    async def _refresh_loop(self) -> None:
        while True:
            if not await process_refresh(self, WORKER_SUBJECT):
                await asyncio.sleep(0.5)

    async def _consume_events(self) -> None:
        async with asyncio.TaskGroup() as group:
            await self._dispatch_events(group)

    async def _run_claimed(self, event: dict[str, Any]) -> None:
        await while_claimed(self.pool, event["claim"], self._handle_event(event))

    async def _dispatch_events(self, group: asyncio.TaskGroup) -> None:
        window = PublicationWindow()
        reconciliation = asyncio.create_task(self._reconciliation_loop())
        loop = asyncio.get_running_loop()
        next_expiry = 0.0
        while True:
            if loop.time() >= next_expiry:
                next_expiry = loop.time() + 30
                try:
                    await expire_files(self.pool, self.domain.name)
                except Exception:
                    log.exception("Could not expire retained knowledge files")
            await self._process_source_delete_outbox()
            await self._process_blob_delete_outbox()
            events = await self._claim_events(limit=1)
            if not events:
                await asyncio.sleep(0.5)
                continue
            for event in events:
                if self.write_buffer:
                    await window.dispatch(group, event["object_path"], partial(self._run_claimed, event))
                else:
                    await self._run_claimed(event)
            if reconciliation.done():
                error = reconciliation.exception()
                if error:
                    log.error("S3 reconciliation loop stopped domain=%s: %s", self.domain.name, error)
                reconciliation = asyncio.create_task(self._reconciliation_loop())

    async def _handle_event(self, event: dict[str, Any]) -> None:
        try:
            with indexing_operation(
                "s3", event["id"], attempt=event["attempts"], queued_at=event["received_at"]
            ):
                await self.process_event(event)
        except Exception as exc:
            log.error("S3 event processing failed inbox_id=%s", event["id"])
            await self._fail_event(event["claim"], event["attempts"], str(exc))
        else:
            await self._finish_event(event["claim"])

    def _verify_buckets(self) -> None:
        versioning = self.s3.get_bucket_versioning(Bucket=self.domain.ingress_bucket)
        if versioning.get("Status") != "Enabled":
            raise RuntimeError(
                f"S3 ingress bucket {self.domain.ingress_bucket!r} must have versioning enabled"
            )
        blob_versioning = self.s3.get_bucket_versioning(Bucket=self.domain.blob_bucket)
        if blob_versioning.get("Status") == "Enabled":
            raise RuntimeError(
                f"Content-addressed bucket {self.domain.blob_bucket!r} must not be versioned"
            )

    async def _ensure_worker_permission(self) -> None:
        async with self.pool.connection() as conn:
            async with conn.transaction():
                cursor = await conn.execute(
                    "SELECT classification FROM collection WHERE id = %s AND deleted_at IS NULL FOR SHARE",
                    (self.collection_id,),
                )
                row = await cursor.fetchone()
                if not row or row[0] != self.domain.name:
                    raise RuntimeError("S3 domain does not match the active collection classification")
                await conn.execute(
                    """
                    INSERT INTO permission (id, collection_id, subject, role_id, actions_override, created_at, created_by)
                    SELECT %s, %s, %s, r.id, NULL, %s, %s
                    FROM role r WHERE r.name = 'editor'
                    ON CONFLICT (collection_id, subject) DO NOTHING
                    """,
                    (uuid4(), self.collection_id, WORKER_SUBJECT, datetime.now(UTC), WORKER_SUBJECT),
                )

    async def _claim_events(self, limit: int, *, bulk: bool = False) -> list[dict[str, Any]]:
        # One statement claims due work and retires abandoned final attempts,
        # including pending rows left behind by older workers. Only legacy
        # processing rows lack a deadline and retain the old 30-minute grace.
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                """
                WITH due AS (
                    SELECT id, attempts >= %s AS exhausted FROM s3_event_inbox
                    WHERE domain = %s AND (NOT %s OR bulk=%s) AND (
                        (state = 'pending' AND (
                            next_attempt_at IS NULL OR next_attempt_at <= clock_timestamp()))
                        OR (state = 'processing' AND COALESCE(
                            next_attempt_at, COALESCE(claimed_at, received_at) + interval '30 minutes'
                        ) <= clock_timestamp())
                    )
                    ORDER BY COALESCE(next_attempt_at, received_at), id
                    LIMIT %s FOR UPDATE SKIP LOCKED
                )
                UPDATE s3_event_inbox e
                SET state = CASE WHEN due.exhausted THEN 'failed' ELSE 'processing' END,
                    attempts = CASE WHEN due.exhausted THEN e.attempts ELSE e.attempts + 1 END,
                    claimed_at = CASE WHEN NOT due.exhausted THEN clock_timestamp() END,
                    next_attempt_at = CASE WHEN NOT due.exhausted
                                          THEN clock_timestamp() + interval '60 seconds' END,
                    last_error = CASE WHEN due.exhausted THEN 'Upload lease expired on final attempt'
                                      ELSE e.last_error END
                FROM due WHERE e.id=due.id
                RETURNING e.id, e.bucket, e.object_path, e.source_version_id, e.event_type,
                          e.is_directory, e.attempts, e.claimed_at, e.state, e.received_at
                """,
                (MAX_ATTEMPTS, self.domain.name, self.bulk_enabled, bulk, limit),
            )
            return [
                {
                    "id": row[0],
                    "bucket": row[1],
                    "object_path": row[2],
                    "source_version_id": row[3],
                    "event_type": row[4],
                    "is_directory": row[5],
                    "attempts": row[6],
                    "claim": EventClaim(row[0], row[7]),
                    "received_at": row[9],
                }
                for row in await cursor.fetchall() if row[8] == "processing"
            ]

    async def _finish_event(self, claim: EventClaim) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                SQL(
                    "UPDATE s3_event_inbox SET state = 'processed', processed_at = clock_timestamp(), "
                    "last_error = NULL, next_attempt_at = NULL WHERE {}"
                ).format(ACTIVE_EVENT).as_string(),
                tuple(claim),
            )

    async def _fail_event(self, claim: EventClaim, attempts: int, message: str) -> None:
        state = "failed" if attempts >= MAX_ATTEMPTS else "pending"
        next_attempt_at = None
        if state == "pending":
            delay = min(RETRY_MAX_SECONDS, RETRY_BASE_SECONDS * (2 ** max(0, attempts - 1)))
            next_attempt_at = datetime.now(UTC) + timedelta(seconds=delay)
        async with self.pool.connection() as conn:
            await conn.execute(
                SQL(
                    "UPDATE s3_event_inbox SET state = %s, last_error = %s, "
                    "next_attempt_at = %s WHERE {}"
                ).format(ACTIVE_EVENT).as_string(),
                (state, message[:4000], next_attempt_at, *claim),
            )

    async def process_event(self, event: dict[str, Any]) -> None:
        # SeaweedFS emits parent-directory metadata updates in addition to
        # object-version notifications. Scanning the whole prefix for each
        # directory update makes a bulk upload quadratic in object count.
        # File-version events drive normal ingestion/deletion; reconciliation
        # repairs anything that was missed.
        if event["is_directory"]:
            return

        key = event["object_path"]
        if event["event_type"] == "delete" and event["source_version_id"]:
            existing = await self._get_logical_file(key, event["source_version_id"])
            if existing and not existing["source_object_deleted"]:
                await self._hard_delete_file(existing)
            else:
                # Re-read the key to detect deletion of an S3 delete marker (restore).
                await self._sync_prefix(event["bucket"], key, exact_key=key, claim=event["claim"])
            return

        # A polled version owns its own retry deadline, even when a newer
        # version of the same key is ready to run.
        version = event["source_version_id"] if self.poll_interval is not None else None
        await self._sync_prefix(
            event["bucket"], key, exact_key=key, claim=event["claim"], version_id=version
        )

    async def _reconciliation_loop(self) -> None:
        while True:
            try:
                async with self.pool.connection() as conn:
                    await conn.execute(
                        """DELETE FROM s3_embedding_batch b USING logical_file lf
                           WHERE b.logical_id=lf.id AND lf.domain=%s AND b.expires_at<=now()""",
                        (self.domain.name,),
                    )
                if self.write_buffer:
                    await asyncio.to_thread(self.write_buffer.sweep)
                await self._reconcile_full_pass()
            except Exception:
                log.exception("S3 reconciliation failed domain=%s", self.domain.name)
                await asyncio.sleep(30)
                continue
            await asyncio.sleep(max(60, self.reconcile_interval))

    async def _reconcile_full_pass(self) -> None:
        """Walk all ingress versions with a DB-persisted page cursor.

        This catches missed Filer notifications. The cursor is advanced only
        after each page has been processed; an interrupted page is replayed.
        """
        while True:
            key_marker, version_marker, scan_started_at = await self._get_reconcile_cursor()
            kwargs: dict[str, Any] = {
                "Bucket": self.domain.ingress_bucket,
                "MaxKeys": 1000,
            }
            if key_marker:
                kwargs["KeyMarker"] = key_marker
            if version_marker:
                kwargs["VersionIdMarker"] = version_marker
            page = await asyncio.to_thread(self.s3.list_object_versions, **kwargs)
            touched_keys: set[str] = set()
            versions = page.get("Versions", [])
            for version in versions:
                key = version["Key"]
                touched_keys.add(key)
                if self.poll_interval is not None:
                    # The poller queues versions with a lease. Never race that
                    # queue by starting an unclaimed upload during reconciliation.
                    continue
                # Do not bypass an inbox retry deadline or race an active upload.
                async with self.pool.connection() as conn:
                    inbox = await conn.execute(
                        """SELECT 1 FROM s3_event_inbox WHERE domain=%s AND bucket=%s
                           AND object_path=%s AND source_version_id IN (%s,%s) AND NOT is_directory
                           AND state IN ('pending','processing','failed') LIMIT 1""",
                        (self.domain.name, self.domain.ingress_bucket, key, str(version.get("VersionId", "null")),
                         "v_" + str(version.get("VersionId", "null"))))
                    if await inbox.fetchone():
                        continue
                await self._ingest_version(self.domain.ingress_bucket, key, version)
            await self._mark_reconciled_versions(
                [
                    (version["Key"], str(version.get("VersionId", "null")))
                    for version in versions
                ],
                scan_started_at,
            )
            for marker in page.get("DeleteMarkers", []):
                touched_keys.add(marker["Key"])
            for key in sorted(touched_keys):
                latest_marker = any(
                    marker.get("Key") == key and marker.get("IsLatest", False)
                    for marker in page.get("DeleteMarkers", [])
                )
                if latest_marker:
                    await self._soft_delete_key(self.domain.ingress_bucket, key)
                elif any(
                    version.get("Key") == key and version.get("IsLatest", False)
                    for version in versions
                ):
                    await self._restore_s3_soft_deleted_key(self.domain.ingress_bucket, key)

            truncated = bool(page.get("IsTruncated"))
            next_key = page.get("NextKeyMarker") if truncated else None
            next_version = page.get("NextVersionIdMarker") if truncated else None
            await self._save_reconcile_cursor(next_key, next_version)
            if not truncated:
                await self._hard_delete_unseen_versions(scan_started_at)
                await self._finish_reconcile_scan()
                return

    async def _get_reconcile_cursor(self) -> tuple[str | None, str | None, datetime]:
        async with self.pool.connection() as conn:
            now = datetime.now(UTC)
            await conn.execute(
                """
                INSERT INTO s3_reconcile_cursor (
                    domain, bucket, key_marker, version_id_marker, scan_started_at, updated_at
                ) VALUES (%s, %s, NULL, NULL, %s, %s)
                ON CONFLICT (domain, bucket) DO UPDATE
                SET scan_started_at = COALESCE(s3_reconcile_cursor.scan_started_at, EXCLUDED.scan_started_at)
                """,
                (self.domain.name, self.domain.ingress_bucket, now, now),
            )
            cursor = await conn.execute(
                """
                SELECT key_marker, version_id_marker, scan_started_at
                FROM s3_reconcile_cursor WHERE domain = %s AND bucket = %s
                """,
                (self.domain.name, self.domain.ingress_bucket),
            )
            row = await cursor.fetchone()
        # The SELECT reads the same domain and bucket as the preceding UPSERT.
        if row is None:
            raise RuntimeError("S3 reconciliation cursor missing after upsert")
        return row[0], row[1], row[2]

    async def _mark_reconciled_versions(
        self,
        versions: list[tuple[str, str]],
        scan_started_at: datetime,
    ) -> None:
        if not versions:
            return
        keys, version_ids = zip(*versions, strict=True)
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE logical_file AS file SET last_reconciled_at = %s
                FROM unnest(%s::text[], %s::text[]) AS seen(source_key, source_version_id)
                WHERE file.domain = %s AND file.source_bucket = %s
                  AND file.source_key = seen.source_key
                  AND file.source_version_id = seen.source_version_id
                """,
                (
                    scan_started_at,
                    list(keys),
                    list(version_ids),
                    self.domain.name,
                    self.domain.ingress_bucket,
                ),
            )

    async def _hard_delete_unseen_versions(self, scan_started_at: datetime) -> None:
        """Remove catalog rows for source versions hard-deleted outside RelRAG.

        Rows changed after the scan began are left for the next pass. This
        avoids deleting a concurrent upload whose key sorts before the current
        S3 page cursor. Versions intentionally removed by the ingestion worker
        are retained via source_object_deleted.
        """
        while True:
            async with self.pool.connection() as conn:
                cursor = await conn.execute(
                    """
                    SELECT id, document_id, blob_key, source_object_deleted
                    FROM logical_file
                    WHERE domain = %s AND source_bucket = %s
                      AND NOT source_object_deleted
                      AND created_at <= %s AND updated_at <= %s
                      AND last_reconciled_at IS DISTINCT FROM %s
                    ORDER BY id LIMIT 100
                    """,
                    (
                        self.domain.name,
                        self.domain.ingress_bucket,
                        scan_started_at,
                        scan_started_at,
                        scan_started_at,
                    ),
                )
                rows = await cursor.fetchall()
            if not rows:
                return
            for row in rows:
                await self._hard_delete_file(
                    {
                        "id": row[0],
                        "document_id": row[1],
                        "blob_key": row[2],
                        "source_object_deleted": row[3],
                    }
                )

    async def _finish_reconcile_scan(self) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE s3_reconcile_cursor
                SET key_marker = NULL, version_id_marker = NULL, scan_started_at = NULL, updated_at = %s
                WHERE domain = %s AND bucket = %s
                """,
                (datetime.now(UTC), self.domain.name, self.domain.ingress_bucket),
            )

    async def _save_reconcile_cursor(
        self, key_marker: str | None, version_marker: str | None
    ) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                """
                UPDATE s3_reconcile_cursor
                SET key_marker = %s, version_id_marker = %s, updated_at = %s
                WHERE domain = %s AND bucket = %s
                """,
                (
                    key_marker,
                    version_marker,
                    datetime.now(UTC),
                    self.domain.name,
                    self.domain.ingress_bucket,
                ),
            )

    async def _sync_prefix(
        self, bucket: str, prefix: str, exact_key: str | None, *, claim: EventClaim,
        version_id: str | None = None,
    ) -> None:
        versions: dict[str, list[dict[str, Any]]] = defaultdict(list)
        markers: dict[str, list[dict[str, Any]]] = defaultdict(list)
        key_marker: str | None = None
        version_marker: str | None = None
        while True:
            kwargs: dict[str, Any] = {
                "Bucket": bucket,
                "Prefix": prefix,
                "MaxKeys": 1000,
            }
            if key_marker:
                kwargs["KeyMarker"] = key_marker
            if version_marker:
                kwargs["VersionIdMarker"] = version_marker
            page = await asyncio.to_thread(self.s3.list_object_versions, **kwargs)
            for item in page.get("Versions", []):
                object_key = item["Key"]
                if exact_key is None or object_key == exact_key:
                    versions[object_key].append(item)
            for item in page.get("DeleteMarkers", []):
                object_key = item["Key"]
                if exact_key is None or object_key == exact_key:
                    markers[object_key].append(item)
            if not page.get("IsTruncated"):
                break
            key_marker = page.get("NextKeyMarker")
            version_marker = page.get("NextVersionIdMarker")

        all_keys = set(versions) | set(markers)
        for object_key in sorted(all_keys):
            for version in versions.get(object_key, []):
                if version_id is not None and str(version.get("VersionId", "null")) != version_id:
                    continue
                await self._ingest_version(bucket, object_key, version, claim=claim)

            latest_delete_marker = any(
                marker.get("IsLatest", False) for marker in markers.get(object_key, [])
            )
            if latest_delete_marker:
                await self._soft_delete_key(bucket, object_key)
            elif versions.get(object_key):
                await self._restore_s3_soft_deleted_key(bucket, object_key)

            current_ids = {str(item.get("VersionId", "null")) for item in versions.get(object_key, [])}
            marker_ids = {str(item.get("VersionId", "null")) for item in markers.get(object_key, [])}
            await self._hard_delete_missing_versions(bucket, object_key, current_ids | marker_ids)

    async def _ingest_version(
        self, bucket: str, key: str, version: dict[str, Any], *, claim: EventClaim | None = None
    ) -> None:
        version_id = str(version.get("VersionId", "null"))
        existing = await self._get_logical_file(key, version_id)
        if existing and existing["state"] in {"ready", "soft_deleted"}:
            # A manual soft delete may hide a pending upload. Its source must
            # survive redelivery so a subsequent restore can finish indexing.
            if not existing["source_object_deleted"] and existing["document_id"] is not None:
                await self._cleanup_ingress_version(bucket, key, version_id, claim=claim)
            return

        body, content_type, s3_metadata = await asyncio.to_thread(
            self._read_object_version, bucket, key, version_id
        )
        filename = key.rsplit("/", 1)[-1] or key
        external_ref_id: str | None = None
        pending_key: str | None = None
        manifest_blob_key: str | None = None
        tombstone_state: str | None = None
        if s3_metadata.get("relrag-manifest") == "1":
            manifest = json.loads(body)
            manifest_blob_key = manifest.get("blob_key")
            if not isinstance(manifest_blob_key, str) or not manifest_blob_key.startswith("blobs/"):
                raise ValueError("Invalid RelRAG S3 reference manifest blob key")
            external_ref_id = manifest.get("external_ref_id")
            if not isinstance(external_ref_id, str) or not external_ref_id:
                raise ValueError("RelRAG S3 reference manifest needs external_ref_id")
            pending_key = _pending_key(manifest.get("pending_key"), external_ref_id)
            if pending_key and (key != f"__relrag_refs/openwebui/{external_ref_id}.json"
                                or not manifest.get("sha256")):
                raise ValueError("Pending upload requires the original reference and digest")
            tombstone_state = await self._get_external_tombstone(external_ref_id)
            if tombstone_state == "hard_deleted":
                await self._enqueue_blob_delete(manifest_blob_key)
                if pending_key:
                    await self._enqueue_blob_delete(pending_key)
                await self._cleanup_ingress_version(bucket, key, version_id, claim=claim)
                await self._delete_hard_delete_tombstone(external_ref_id)
                return
            if tombstone_state or version.get("IsLatest") is False:
                return
            filename = manifest.get("filename") or filename
            if not isinstance(filename, str) or not filename:
                raise ValueError("Invalid RelRAG S3 reference manifest filename")
            expected_sha256 = manifest.get("sha256")
            body, content_type = await asyncio.to_thread(
                self._manifest_bytes, manifest_blob_key, pending_key
            )
            if expected_sha256 and hashlib.sha256(body).hexdigest() != expected_sha256:
                raise ValueError("RelRAG S3 reference manifest content hash mismatch")
            s3_metadata = {
                **s3_metadata,
                **(manifest.get("metadata") if isinstance(manifest.get("metadata"), dict) else {}),
            }
        sha256 = hashlib.sha256(body).digest()
        parsed = None
        if existing:
            async with self.pool.connection() as conn:
                cursor = await conn.execute(
                    "SELECT extraction, preview FROM logical_file WHERE id=%s AND content_sha256=%s",
                    (existing["id"], sha256))
                row = await cursor.fetchone()
                if row and row[0] and row[0].get("version") == get_settings().parser_version:
                    parsed = restore(*row)
        if parsed is None:
            with measure("parse"):
                parsed = await asyncio.to_thread(parse_file, body, filename, content_type)
        dedup_digest = hmac.new(self.domain.dedup_secret, sha256, hashlib.sha256).digest()
        blob_key = "blobs/" + dedup_digest.hex()

        props: dict[str, tuple[str, str]] = {
            key_name: (str(value), str(value_type))
            for key_name, (value, value_type) in parsed.properties.items()
        }
        props.update(
            {
                "s3_domain": (self.domain.name, PropertyType.STRING.value),
                "s3_bucket": (bucket, PropertyType.STRING.value),
                "s3_key": (key, PropertyType.STRING.value),
                "s3_version_id": (version_id, PropertyType.STRING.value),
                "content_sha256": (sha256.hex(), PropertyType.STRING.value),
            }
        )
        if external_ref_id:
            props["external_ref_id"] = (external_ref_id, PropertyType.STRING.value)
        # The outbox must not remove a blob between HEAD/PUT and the first
        # committed logical_file reference. After commit even pending references
        # protect it, so release both the lock and connection before embedding.
        attempt = uuid4().hex
        async with self.pool.connection() as conn, conn.transaction():
            await lock_blob(conn, self.domain.name, blob_key)
            await self._ensure_canonical_blob(
                blob_key=blob_key, sha256=sha256, body=body, content_type=content_type
            )
            staged = await stage(
                conn, domain=self.domain.name, bucket=bucket, key=key, version=version_id,
                ref=external_ref_id, name=filename, collection=self.collection_id,
                blob=blob_key, digest=sha256, metadata=s3_metadata, parsed=parsed,
                size=len(body), mime=content_type, claim=claim, attempt=attempt)
            if staged is not None and pending_key:
                # Persist cleanup in the very transaction that protects the canonical
                # object, even if the worker dies before publishing the embeddings.
                await self._queue_blob_delete(conn, pending_key)
        if staged is None:
            return

        # A replay or reconciliation can restage this version. Only the attempt
        # that produced the current extraction may publish it or mark it failed.
        try:
            async with scoped_upload(
                self.write_buffer, bulk=hints.active.get(), domain=self.domain.name, event_id=claim.id if claim else None,
                knowledge=s3_metadata.get("OpenWebUI-Knowledge-Id"), reference=external_ref_id,
                name=filename, version=version_id, digest=sha256, owner=s3_metadata.get("OpenWebUI-User-Id"),
            ) as scope:
                await self.load_document.execute(
                    WORKER_SUBJECT,
                    DocumentCreateInput(
                        collection_id=self.collection_id, content=parsed.text,
                        properties=props, source_hash=dedup_digest, source_segments=parsed.source_segments),
                    source=IndexSource(staged, version_id, sha256, knowledge_id=scope, managed=bool(external_ref_id),
                                       bulk=hints.active.get() and bool(scope),
                                       ingest_claim=claim, ingest_attempt=attempt),
                )
        except Exception:
            async with self.pool.connection() as conn, conn.transaction():
                await conn.execute(
                    "UPDATE logical_file SET state='failed', updated_at=now() WHERE id=%s AND state='pending' "
                    "AND source_version_id=%s AND content_sha256=%s AND extraction->>'attempt'=%s",
                    (staged, version_id, sha256, attempt))
                if claim is not None:
                    await claim.require_current(conn)
            raise

        await self._cleanup_ingress_version(bucket, key, version_id, claim=claim)

    async def _get_external_tombstone(self, external_ref_id: str) -> str | None:
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                "SELECT state FROM s3_external_file_tombstone "
                "WHERE external_ref_id = %s AND domain = %s AND collection_id = %s",
                (external_ref_id, self.domain.name, self.collection_id),
            )
            row = await cursor.fetchone()
        return str(row[0]) if row else None

    async def _delete_hard_delete_tombstone(self, external_ref_id: str) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "DELETE FROM s3_external_file_tombstone "
                "WHERE external_ref_id = %s AND domain = %s AND collection_id = %s "
                "AND state = 'hard_deleted'",
                (external_ref_id, self.domain.name, self.collection_id),
            )

    async def _enqueue_blob_delete(self, blob_key: str) -> None:
        async with self.pool.connection() as conn:
            await self._queue_blob_delete(conn, blob_key)

    async def _queue_blob_delete(self, conn: AsyncConnection, blob_key: str) -> None:
        await conn.execute(
            """
            INSERT INTO s3_blob_delete_outbox (domain, blob_key, state, attempts, created_at)
            VALUES (%s, %s, 'pending', 0, %s)
            ON CONFLICT (domain, blob_key) DO UPDATE
            SET state = 'pending', last_error = NULL, processed_at = NULL
            """,
            (self.domain.name, blob_key, datetime.now(UTC)),
        )

    async def _process_blob_delete_outbox(self, limit: int = 20) -> None:
        async with self.pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(
                    "UPDATE s3_blob_delete_outbox SET state = 'pending' "
                    "WHERE domain = %s AND state = 'processing' "
                    "AND created_at < now() - interval '5 minutes'",
                    (self.domain.name,),
                )
                cursor = await conn.execute(
                    """
                    SELECT id, blob_key FROM s3_blob_delete_outbox
                    WHERE domain = %s AND state = 'pending'
                    ORDER BY id LIMIT %s FOR UPDATE SKIP LOCKED
                    """,
                    (self.domain.name, limit),
                )
                rows = await cursor.fetchall()
                if rows:
                    await conn.execute(
                        "UPDATE s3_blob_delete_outbox SET state = 'processing', attempts = attempts + 1 "
                        "WHERE id = ANY(%s)",
                        ([row[0] for row in rows],),
                    )

        for outbox_id, blob_key in rows:
            async with self.pool.connection() as conn:
                try:
                    async with conn.transaction():
                        await lock_blob(conn, self.domain.name, blob_key)
                        cursor = await conn.execute(
                            "SELECT 1 FROM logical_file WHERE domain = %s AND blob_key = %s LIMIT 1",
                            (self.domain.name, blob_key),
                        )
                        if await cursor.fetchone() is None:
                            await _finish_blob_io(
                                asyncio.to_thread(
                                    self.s3.delete_object,
                                    Bucket=self.domain.blob_bucket,
                                    Key=blob_key,
                                )
                            )
                            await conn.execute(
                                "DELETE FROM s3_blob WHERE domain = %s AND blob_key = %s",
                                (self.domain.name, blob_key),
                            )
                        await conn.execute(
                            "UPDATE s3_blob_delete_outbox SET state = 'done', processed_at = %s, "
                            "last_error = NULL WHERE id = %s",
                            (datetime.now(UTC), outbox_id),
                        )
                except Exception as exc:
                    log.exception("Blob delete outbox failed domain=%s key=%s", self.domain.name, blob_key)
                    await conn.execute(
                        "UPDATE s3_blob_delete_outbox SET state = 'pending', last_error = %s WHERE id = %s",
                        (str(exc)[:4000], outbox_id),
                    )

    async def _process_source_delete_outbox(self, limit: int = 20) -> None:
        async with self.pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(
                    "UPDATE s3_source_delete_outbox SET state = 'pending' "
                    "WHERE domain = %s AND state = 'processing' "
                    "AND created_at < now() - interval '5 minutes'",
                    (self.domain.name,),
                )
                cursor = await conn.execute(
                    """
                    SELECT id, source_bucket, source_key, source_version_id, external_ref_id
                    FROM s3_source_delete_outbox
                    WHERE domain = %s AND state = 'pending'
                    ORDER BY id LIMIT %s FOR UPDATE SKIP LOCKED
                    """,
                    (self.domain.name, limit),
                )
                rows = await cursor.fetchall()
                if rows:
                    await conn.execute(
                        "UPDATE s3_source_delete_outbox SET state = 'processing', attempts = attempts + 1 "
                        "WHERE id = ANY(%s)",
                        ([row[0] for row in rows],),
                    )

        for outbox_id, bucket, key, version_id, external_ref_id in rows:
            try:
                await asyncio.to_thread(
                    self.s3.delete_object,
                    Bucket=bucket,
                    Key=key,
                    VersionId=version_id,
                )
            except ClientError as exc:
                if _client_error_code(exc) not in {"NoSuchVersion", "NoSuchKey", "NotFound"}:
                    log.exception(
                        "Source object delete failed domain=%s bucket=%s key=%s",
                        self.domain.name,
                        bucket,
                        key,
                    )
                    async with self.pool.connection() as conn:
                        await conn.execute(
                            "UPDATE s3_source_delete_outbox SET state = 'pending', last_error = %s "
                            "WHERE id = %s",
                            (str(exc)[:4000], outbox_id),
                        )
                    continue
            async with self.pool.connection() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "UPDATE s3_source_delete_outbox SET state = 'done', processed_at = %s, "
                        "last_error = NULL WHERE id = %s",
                        (datetime.now(UTC), outbox_id),
                    )
                    if external_ref_id:
                        await conn.execute(
                            "DELETE FROM s3_external_file_tombstone "
                            "WHERE external_ref_id = %s AND domain = %s "
                            "AND collection_id = %s AND state = 'hard_deleted'",
                            (external_ref_id, self.domain.name, self.collection_id),
                        )

    @measure("s3_read")
    def _read_object_version(
        self, bucket: str, key: str, version_id: str
    ) -> tuple[bytes, str | None, dict[str, str]]:
        response = self.s3.get_object(Bucket=bucket, Key=key, VersionId=version_id)
        content_length = int(response.get("ContentLength", 0))
        if content_length > MAX_OBJECT_BYTES:
            response["Body"].close()
            raise ValueError(
                f"S3 object {key!r} is {content_length} bytes; configured limit is {MAX_OBJECT_BYTES}"
            )
        data = response["Body"].read(MAX_OBJECT_BYTES + 1)
        response["Body"].close()
        if len(data) > MAX_OBJECT_BYTES:
            raise ValueError(f"S3 object {key!r} exceeded the configured read limit")
        return data, response.get("ContentType"), response.get("Metadata", {})

    @measure("s3_read")
    def _manifest_bytes(self, key: str, pending: str | None) -> tuple[bytes, str | None]:
        try:
            return self._read_canonical_blob(key)
        except ClientError as exc:
            if pending is None or _client_error_code(exc) not in {"NoSuchKey", "NotFound", "404"}:
                raise
            # A previous, identical upload can expire before this manifest is consumed.
            return self._read_canonical_blob(pending)

    def _read_canonical_blob(self, blob_key: str) -> tuple[bytes, str | None]:
        response = self.s3.get_object(Bucket=self.domain.blob_bucket, Key=blob_key)
        try:
            if int(response.get("ContentLength", 0)) > MAX_OBJECT_BYTES:
                raise ValueError(f"Canonical S3 object {blob_key!r} exceeds the configured size limit")
            data = response["Body"].read(MAX_OBJECT_BYTES + 1)
        finally:
            response["Body"].close()
        if len(data) > MAX_OBJECT_BYTES:
            raise ValueError(f"Canonical S3 object {blob_key!r} exceeded the configured read limit")
        return data, response.get("ContentType")

    async def _ensure_canonical_blob(
        self,
        *,
        blob_key: str,
        sha256: bytes,
        body: bytes,
        content_type: str | None,
    ) -> None:
        exists = await asyncio.to_thread(self._canonical_blob_matches, blob_key, sha256.hex())
        if exists:
            return
        await _finish_blob_io(
            asyncio.to_thread(
                self.s3.put_object,
                Bucket=self.domain.blob_bucket,
                Key=blob_key,
                Body=body,
                ContentType=content_type or "application/octet-stream",
                Metadata={"sha256": sha256.hex(), "relrag-domain": self.domain.name},
            )
        )

    def _canonical_blob_matches(self, blob_key: str, sha256_hex: str) -> bool:
        try:
            response = self.s3.head_object(Bucket=self.domain.blob_bucket, Key=blob_key)
        except ClientError as exc:
            if _client_error_code(exc) in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise
        stored_sha = (response.get("Metadata") or {}).get("sha256")
        if stored_sha and not hmac.compare_digest(stored_sha, sha256_hex):
            raise RuntimeError(f"Content-address collision or corruption at {blob_key}")
        return True

    async def _cleanup_ingress_version(
        self, bucket: str, key: str, version_id: str, *, claim: EventClaim | None = None
    ) -> None:
        async with self.pool.connection() as conn:
            if claim is not None:
                await claim.require_current(conn)
            await conn.execute(
                """
                UPDATE logical_file SET source_object_deleted = true, updated_at = %s
                WHERE domain = %s AND source_bucket = %s AND source_key = %s
                  AND source_version_id = %s
                """,
                (datetime.now(UTC), self.domain.name, bucket, key, version_id),
            )
        try:
            await asyncio.to_thread(
                self.s3.delete_object,
                Bucket=bucket,
                Key=key,
                VersionId=version_id,
            )
        except ClientError as exc:
            if _client_error_code(exc) not in {"NoSuchVersion", "NoSuchKey", "NotFound"}:
                async with self.pool.connection() as conn:
                    await conn.execute(
                        """
                        UPDATE logical_file SET source_object_deleted = false, updated_at = %s
                        WHERE domain = %s AND source_bucket = %s AND source_key = %s
                          AND source_version_id = %s
                        """,
                        (datetime.now(UTC), self.domain.name, bucket, key, version_id),
                    )
                raise

    async def _get_logical_file(self, key: str, version_id: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                """
                SELECT id, document_id, blob_key, state, source_object_deleted
                FROM logical_file
                WHERE domain = %s AND source_bucket = %s AND source_key = %s
                  AND source_version_id = %s
                """,
                (self.domain.name, self.domain.ingress_bucket, key, version_id),
            )
            row = await cursor.fetchone()
        if not row:
            return None
        return {
            "id": row[0],
            "document_id": row[1],
            "blob_key": row[2],
            "state": row[3],
            "source_object_deleted": row[4],
        }

    async def _soft_delete_key(self, bucket: str, key: str) -> None:
        async with self.pool.connection() as conn:
            async with conn.transaction():
                cursor = await conn.execute(
                    """
                    UPDATE logical_file SET state = 'soft_deleted', delete_source = 's3_delete_marker',
                           deleted_at = %s, updated_at = %s
                    WHERE domain = %s AND source_bucket = %s AND source_key = %s
                      AND state = 'ready'
                    RETURNING document_id
                    """,
                    (datetime.now(UTC), datetime.now(UTC), self.domain.name, bucket, key),
                )
                document_ids = {row[0] for row in await cursor.fetchall() if row[0]}
                for document_id in document_ids:
                    await conn.execute(
                        """
                        UPDATE document SET deleted_at = %s
                        WHERE id = %s AND NOT EXISTS (
                            SELECT 1 FROM logical_file
                            WHERE document_id = %s AND state = 'ready'
                        )
                        """,
                        (datetime.now(UTC), document_id, document_id),
                    )

    async def _restore_s3_soft_deleted_key(self, bucket: str, key: str) -> None:
        async with self.pool.connection() as conn:
            async with conn.transaction():
                cursor = await conn.execute(
                    """
                    UPDATE logical_file SET state = 'ready', delete_source = NULL,
                           deleted_at = NULL, updated_at = %s
                    WHERE domain = %s AND source_bucket = %s AND source_key = %s
                      AND state = 'soft_deleted' AND delete_source = 's3_delete_marker'
                    RETURNING document_id
                    """,
                    (datetime.now(UTC), self.domain.name, bucket, key),
                )
                document_ids = {row[0] for row in await cursor.fetchall() if row[0]}
                for document_id in document_ids:
                    await conn.execute(
                        "UPDATE document SET deleted_at = NULL, updated_at = %s WHERE id = %s",
                        (datetime.now(UTC), document_id),
                    )

    async def _hard_delete_missing_versions(
        self, bucket: str, key: str, current_ids: set[str]
    ) -> None:
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                """
                SELECT id, document_id, blob_key, source_version_id, source_object_deleted
                FROM logical_file
                WHERE domain = %s AND source_bucket = %s AND source_key = %s
                """,
                (self.domain.name, bucket, key),
            )
            rows = await cursor.fetchall()
        for row in rows:
            if str(row[3]) not in current_ids and not row[4]:
                await self._hard_delete_file(
                    {
                        "id": row[0],
                        "document_id": row[1],
                        "blob_key": row[2],
                        "source_object_deleted": row[4],
                    }
                )

    async def _hard_delete_file(self, logical_file: dict[str, Any]) -> None:
        async with self.pool.connection() as conn:
            async with conn.transaction():
                if logical_file.get("blob_key"):
                    await lock_blob(conn, self.domain.name, logical_file["blob_key"])
                # Cleanup or publication can win after the scan reads the row.
                cursor = await conn.execute(
                    "DELETE FROM logical_file WHERE id = %s AND domain = %s "
                    "AND NOT source_object_deleted RETURNING document_id, blob_key",
                    (logical_file["id"], self.domain.name),
                )
                removed = await cursor.fetchone()
                if not removed:
                    return
                document_id, blob_key = removed
                if document_id:
                    await conn.execute(
                        "DELETE FROM document WHERE id = %s AND NOT EXISTS "
                        "(SELECT 1 FROM logical_file WHERE document_id = %s)",
                        (document_id, document_id),
                    )
                if blob_key:
                    cursor = await conn.execute(
                        "SELECT 1 FROM logical_file WHERE domain = %s AND blob_key = %s LIMIT 1",
                        (self.domain.name, blob_key),
                    )
                    if await cursor.fetchone() is None:
                        await conn.execute(
                            """
                            INSERT INTO s3_blob_delete_outbox (
                                domain, blob_key, state, attempts, created_at
                            ) VALUES (%s, %s, 'pending', 0, %s)
                            ON CONFLICT (domain, blob_key) DO UPDATE
                            SET state = 'pending', last_error = NULL, processed_at = NULL
                            """,
                            (self.domain.name, blob_key, datetime.now(UTC)),
                        )
