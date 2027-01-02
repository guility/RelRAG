"""Version-local extraction cache. No pending file is attached to a searchable pack."""

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any
from uuid import UUID, uuid4

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from relrag.config import get_settings
from relrag.domain.value_objects import SourceSegment
from relrag.infrastructure.document_parsers.base import ParseResult
from relrag.infrastructure.s3_ingestion.reindex_lease import EventClaim


async def lock_blob(conn: AsyncConnection, domain: str, blob: str) -> None:
    """Serialize reference creation, last-reference removal and physical deletion."""
    await conn.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"{domain}:{blob}",)
    )


def snapshot(parsed: ParseResult) -> dict[str, object]:
    return {
        "version": get_settings().parser_version,
        "text": parsed.text,
        "properties": parsed.properties,
        "segments": [asdict(segment) for segment in parsed.source_segments],
    }


def restore(data: Mapping[str, Any], preview: bytes | None) -> ParseResult:
    result = ParseResult(
        data["text"], data["properties"], [SourceSegment(**s) for s in data["segments"]]
    )
    result.preview = preview
    return result


async def stage(
    conn: AsyncConnection,
    *,
    domain: str,
    bucket: str,
    key: str,
    version: str,
    ref: str | None,
    name: str,
    collection: UUID,
    blob: str,
    digest: bytes,
    metadata: Mapping[str, object],
    parsed: ParseResult,
    size: int,
    mime: str | None,
    claim: EventClaim | None = None,
    attempt: str | None = None,
) -> UUID | None:
    async with conn.transaction():
        if ref:
            # An Open WebUI reference is immutable and unique. A different
            # upload needs its own reference even if both names are identical.
            cursor = await conn.execute(
                """SELECT domain, source_bucket, source_key, source_version_id, content_sha256
                   FROM logical_file WHERE external_ref_id=%s""",
                (ref,),
            )
            previous = await cursor.fetchone()
            if previous and tuple(previous) != (domain, bucket, key, version, digest):
                raise ValueError("Conflicting source version or content for file reference")

        await conn.execute(
            """INSERT INTO s3_blob (domain,blob_key,content_sha256,byte_size,content_type,created_at)
               VALUES (%s,%s,%s,%s,%s,now()) ON CONFLICT (domain,content_sha256) DO NOTHING""",
            (domain, blob, digest, size, mime),
        )
        cursor = await conn.execute(
            """INSERT INTO logical_file AS lf
               (id,domain,source_bucket,source_key,source_version_id,external_ref_id,display_name,
                collection_id,blob_key,content_sha256,metadata,state,extraction,preview,created_at,updated_at)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'pending',%s,%s,now(),now())
               ON CONFLICT (domain,source_bucket,source_key,source_version_id)
               DO UPDATE SET extraction = EXCLUDED.extraction, preview = EXCLUDED.preview,
                             state = 'pending', updated_at = now()
               WHERE lf.state IN ('pending','failed') AND lf.content_sha256 = EXCLUDED.content_sha256
                     AND lf.document_id IS NULL
                     -- Another live event owns the staged version. Reconciliation
                     -- and duplicate events must not continually replace each other.
                     AND NOT EXISTS (
                         SELECT 1 FROM s3_event_inbox e
                         WHERE e.id=(lf.extraction->>'inbox')::bigint
                           AND e.id IS DISTINCT FROM %s::bigint
                           AND e.state='processing'
                           AND e.next_attempt_at>clock_timestamp()
                     )
               RETURNING id""",
            (
                uuid4(),
                domain,
                bucket,
                key,
                version,
                ref,
                name,
                collection,
                blob,
                digest,
                Jsonb(metadata),
                Jsonb({**snapshot(parsed), "attempt": attempt, "inbox": claim.id if claim else None}),
                parsed.preview,
                claim.id if claim else None,
            ),
        )
        row = await cursor.fetchone()
        if claim is not None:
            await claim.require_current(conn)
        return row[0] if row else None
