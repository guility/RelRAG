"""Optional discovery for small versioned ingress buckets without a Filer broker."""

import asyncio
import hashlib
import logging
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from relrag.infrastructure.s3_ingestion.worker import S3IngestionWorker

log = logging.getLogger(__name__)


def poll_interval() -> int | None:
    value = os.getenv("RELRAG_S3_POLL_INTERVAL_SECONDS")
    if value is None:
        return None
    if not value.isdecimal() or not 1 <= int(value) <= 60:
        raise ValueError("RELRAG_S3_POLL_INTERVAL_SECONDS must be an integer from 1 to 60")
    return int(value)


async def poll_versions(worker: "S3IngestionWorker", interval: int) -> None:
    while True:
        try:
            await poll_once(worker)
        except Exception:
            log.exception("S3 polling failed domain=%s", worker.domain.name)
            await asyncio.sleep(max(interval, 5))
        else:
            await asyncio.sleep(interval)


async def poll_once(worker: "S3IngestionWorker") -> None:
    """Discover uploads only. Reconciliation still owns delete markers and missing objects."""
    bucket = worker.domain.ingress_bucket
    params: dict[str, Any] = {"Bucket": bucket, "MaxKeys": 1000}
    while True:
        page = await asyncio.to_thread(worker.s3.list_object_versions, **params)
        versions = [
            (v["Key"], str(v.get("VersionId", "null")))
            for v in page.get("Versions", [])
            # An older Open WebUI reference must not republish a replaced manifest.
            if v.get("IsLatest", True) or not v["Key"].startswith("__relrag_refs/openwebui/")
        ]
        if versions:
            await _enqueue(worker, versions)
        if not page.get("IsTruncated"):
            return
        marker = page["NextKeyMarker"], page.get("NextVersionIdMarker")
        if marker == (params.get("KeyMarker"), params.get("VersionIdMarker")):
            raise RuntimeError("S3 version listing did not advance")
        params["KeyMarker"] = marker[0]
        params.pop("VersionIdMarker", None)
        if marker[1]:
            params["VersionIdMarker"] = marker[1]


async def _enqueue(worker: "S3IngestionWorker", versions: list[tuple[str, str]], *, bulk: bool = False) -> None:
    domain, bucket = worker.domain.name, worker.domain.ingress_bucket
    keys, ids = zip(*versions, strict=True)
    # Reuse the durable inbox (leases, retry deadlines, status and checkpoints).
    # Negative partitions cannot collide with Kafka. No consumer offsets are advanced.
    positions = [
        "poll:" + hashlib.sha256("\0".join((domain, bucket, key, version)).encode()).hexdigest()
        for key, version in versions
    ]
    async with worker.pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO s3_event_inbox AS e (
                domain, bucket, object_path, source_version_id, event_type,
                kafka_topic, kafka_partition, kafka_offset, payload, received_at, bulk
            )
            SELECT %s, %s, v.path, v.version, 'create', v.position, -1, 0, ''::bytea, now(), flags.bulk
            FROM unnest(%s::text[], %s::text[], %s::text[]) AS v(path, version, position)
            CROSS JOIN (SELECT %s::boolean AS bulk) flags
            WHERE NOT EXISTS (
                SELECT 1 FROM logical_file l WHERE l.domain=%s AND l.source_bucket=%s
                  AND l.source_key=v.path AND l.source_version_id=v.version
                  AND l.state IN ('ready','soft_deleted')
            ) AND NOT EXISTS (
                SELECT 1 FROM s3_external_file_tombstone t WHERE t.domain=%s
                  AND t.external_ref_id=substring(v.path from '^__relrag_refs/openwebui/(.*)[.]json$')
                  AND t.state='soft_deleted'
            ) AND NOT EXISTS (
                SELECT 1 FROM s3_event_inbox k WHERE k.domain=%s AND k.bucket=%s
                  AND k.object_path=v.path AND k.source_version_id IN (v.version, 'v_' || v.version)
                  AND NOT k.is_directory
                  AND k.state IN ('pending','processing','failed')
            )
            ON CONFLICT (kafka_topic, kafka_partition, kafka_offset) DO UPDATE
            SET state='pending', bulk=excluded.bulk, attempts=0, processed_at=NULL, received_at=now()
            -- Only a restored, still unindexed version may need a completed event again.
            WHERE e.state = 'processed'
            """,
            (
                domain,
                bucket,
                list(keys),
                list(ids),
                positions,
                bulk,
                domain,
                bucket,
                domain,
                domain,
                bucket,
            ),
        )
