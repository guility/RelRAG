"""Register managed references independently of parsers and embedding queues."""

import asyncio
import hashlib
import hmac
import json
import logging
import re
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from relrag.infrastructure.s3_ingestion.extraction import lock_blob

if TYPE_CHECKING:
    from relrag.infrastructure.s3_ingestion.worker import S3IngestionWorker

log = logging.getLogger(__name__)
_LIMIT = 64 * 1024
_PREFIX = "__relrag_refs/openwebui/"


def _current_manifest(
    worker: "S3IngestionWorker", key: str, version: str
) -> tuple[dict[str, Any], str] | None:
    # Use only the current immutable manifest. An old version, a deletion marker
    # or a forged reference must not create a new owner or membership.
    obj = worker.s3.get_object(Bucket=worker.domain.ingress_bucket, Key=key)
    try:
        actual = obj.get("VersionId")
        if not actual or version not in (actual, "v_" + actual):
            return None
        if obj.get("Metadata", {}).get("relrag-manifest") != "1":
            return None
        body = obj["Body"].read(_LIMIT + 1)
    finally:
        obj["Body"].close()
    if len(body) > _LIMIT:
        return None
    data = json.loads(body)
    if not isinstance(data, dict) or data.get("version") != 1:
        return None
    return data, actual


def _matches_upload(key: str, data: dict[str, Any]) -> bool:
    ref, meta = data.get("external_ref_id"), data.get("metadata")
    if not isinstance(ref, str) or key != f"{_PREFIX}{ref}.json" or str(UUID(ref)) != ref:
        return False
    if not isinstance(meta, dict) or meta.get("OpenWebUI-File-Id") != ref:
        return False
    if "OpenWebUI-Knowledge-Ids" in meta:
        return False
    required = (
        meta.get("OpenWebUI-User-Id"),
        meta.get("OpenWebUI-Knowledge-Id"),
        data.get("filename"),
    )
    return all(isinstance(value, str) and value.strip() for value in required)


def _manifest(worker: "S3IngestionWorker", key: str, version: str) -> dict[str, Any] | None:
    current = _current_manifest(worker, key, version)
    if current is None:
        return None
    data, actual = current
    if not _matches_upload(key, data):
        return None
    if not re.fullmatch("[a-f0-9]{64}", str(data.get("sha256"))):
        return None
    digest = bytes.fromhex(data["sha256"])
    blob = "blobs/" + hmac.new(worker.domain.dedup_secret, digest, hashlib.sha256).hexdigest()
    if data.get("blob_key") != blob:
        return None
    return {**data, "digest": digest, "source_version": actual}


async def register(worker: "S3IngestionWorker", key: str, version: str, state: str) -> None:
    data = await asyncio.to_thread(_manifest, worker, key, version)
    if not data:
        return
    domain = worker.domain.name
    blob, ref = data["blob_key"], data["external_ref_id"]
    async with worker.pool.connection() as conn, conn.transaction():
        await lock_blob(conn, domain, blob)
        if not await asyncio.to_thread(worker._canonical_blob_matches, blob, data["sha256"]):
            return
        # Do not publish content, replace an existing membership, or resurrect
        # an upload already retired by a concurrent delete. The normal stage
        # verifies the actual bytes and preserves the current membership.
        await conn.execute(
            """INSERT INTO logical_file
               (id,domain,source_bucket,source_key,source_version_id,external_ref_id,display_name,
                collection_id,blob_key,content_sha256,metadata,state,created_at,updated_at)
               SELECT %s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,now(),now()
               WHERE NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone WHERE external_ref_id=%s)
               ON CONFLICT DO NOTHING""",
            (
                uuid4(),
                domain,
                worker.domain.ingress_bucket,
                key,
                data["source_version"],
                ref,
                data["filename"],
                worker.collection_id,
                blob,
                data["digest"],
                Jsonb(data["metadata"]),
                "failed" if state == "failed" else "pending",
                ref,
            ),
        )


async def scan(worker: "S3IngestionWorker", after: int) -> int:
    """Bound each page and advance even on invalid objects. Never claim or reset a delivery."""
    async with worker.pool.connection() as conn:
        cursor = await conn.execute(
            """SELECT e.id, e.object_path, e.source_version_id, e.state FROM s3_event_inbox e
               WHERE e.domain=%s AND e.bucket=%s AND e.id>%s AND e.event_type='create'
                 AND NOT e.is_directory AND e.state IN ('pending','processing','failed')
                 AND (NOT e.bulk OR e.state='failed')
                 AND e.object_path ~ '^__relrag_refs/openwebui/[a-f0-9-]{36}[.]json$'
                 AND NOT EXISTS (SELECT 1 FROM logical_file f WHERE f.external_ref_id =
                     substring(e.object_path from '^__relrag_refs/openwebui/(.*)[.]json$'))
               ORDER BY e.id LIMIT 64""",
            (worker.domain.name, worker.domain.ingress_bucket, after),
        )
        rows = await cursor.fetchall()
    for event_id, key, version, state in rows:
        try:
            await register(worker, key, version, state)
        except Exception as exc:
            log.warning(
                "Cannot register managed upload inbox_id=%s (%s)", event_id, type(exc).__name__
            )
    return int(rows[-1][0]) if rows else 0


async def register_manifests(worker: "S3IngestionWorker") -> None:
    after = 0
    while True:
        try:
            after = await scan(worker, after)
        except Exception:
            log.exception("Managed registration unavailable domain=%s", worker.domain.name)
            after = 0
        if not after:
            await asyncio.sleep(3)
