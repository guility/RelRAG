"""Two-phase admission. Never hold a catalogue transaction across transfer to S3."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import BinaryIO
from uuid import UUID, uuid4

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from relrag.application.knowledge import Record, Rejected, conflict, digest, etag, missing
from relrag.infrastructure.knowledge.catalogue import (
    access,
    admit,
    enqueue,
    lock,
    one,
    operations,
    required,
)
from relrag.infrastructure.knowledge.objects import Originals


async def _operation(
    conn: AsyncConnection, kb: UUID, actor: str, op: UUID, kind: str
) -> Record | None:
    await lock(conn, digest([str(kb), actor, str(op)]))
    row = await one(
        conn,
        """SELECT *,deadline>clock_timestamp() AS live FROM kb_operations
        WHERE knowledge_id=%s AND actor=%s AND operation_id=%s FOR UPDATE""",
        (kb, actor, op),
    )
    if row and (row["kind"] != kind or (not row["token"] and not row["work_id"])):
        raise conflict()
    return row


@asynccontextmanager
async def reserve(
    pool: AsyncConnectionPool, domain: str, actor: str, kb: UUID, op: UUID
) -> AsyncIterator[UUID | None]:
    token: UUID | None = uuid4()
    async with access(pool, domain, kb, actor, "editor") as (conn, _):
        row = await _operation(conn, kb, actor, op, "upload")
        if row and row["live"]:
            raise conflict()
        if row and row["work_id"]:
            token = None
        else:
            await lock(conn, digest(["transfers", domain, actor]))
            allowance = max(1, int(os.getenv("RELRAG_KB_PUBLISHER_TRANSFERS", "4")))
            if await one(
                conn,
                """SELECT 1 FROM kb_operations o JOIN kb_base b ON b.id=o.knowledge_id
                    WHERE o.actor=%s AND b.domain=%s AND o.token IS NOT NULL AND o.deadline>clock_timestamp()
                    LIMIT 1 OFFSET %s""",
                (actor, domain, allowance - 1),
            ):
                raise Rejected(429, "RATE_LIMITED", "Publisher transfer limit reached")
            await conn.execute(
                """INSERT INTO kb_operations
                 (knowledge_id,actor,operation_id,canonical_id,kind,token,deadline)
                 VALUES (%s,%s,%s,%s,'upload',%s,clock_timestamp()+interval '15 minutes')
                 ON CONFLICT (knowledge_id,actor,operation_id) DO UPDATE SET
                 token=EXCLUDED.token,deadline=EXCLUDED.deadline,started_at=clock_timestamp()""",
                (kb, actor, op, op, token),
            )
    try:
        yield token
    except BaseException:
        if token:
            async with pool.connection() as conn:
                await conn.execute(
                    """DELETE FROM kb_operations WHERE knowledge_id=%s AND actor=%s
                    AND operation_id=%s AND token=%s""",
                    (kb, actor, op, token),
                )
        raise


async def _predecessor(
    conn: AsyncConnection, domain: str, actor: str, kb: UUID, data: Record
) -> tuple[UUID | None, Record | None]:
    external = data["external_id"]
    await lock(conn, digest([domain, actor, external]))
    file = await one(
        conn,
        "SELECT * FROM kb_files WHERE domain=%s AND actor=%s AND external_id=%s FOR UPDATE",
        (domain, actor, external),
    )
    if not file:
        if "previous_version_id" in data or await one(
            conn,
            "SELECT 1 FROM kb_commands WHERE domain=%s AND actor=%s AND key=%s",
            (domain, actor, "origin/" + digest(external)),
        ):
            raise conflict()
        return None, None
    if file["origin"] != kb:
        raise conflict()
    prior = await one(
        conn,
        """SELECT o.* FROM kb_versions v JOIN kb_jobs j ON v.id=j.version_id
        JOIN kb_operations o ON o.work_id=j.id
        WHERE v.file_id=%s AND v.source_version=%s AND o.knowledge_id=%s AND o.actor=%s
          AND o.kind='upload' AND o.operation_id=o.canonical_id""",
        (file["id"], data["source_version"], kb, actor),
    )
    if prior:
        if prior["digest"] != digest(data):
            raise conflict()
        return file["id"], prior
    binding = await one(
        conn,
        """SELECT * FROM kb_members WHERE file_id=%s
        AND knowledge_id=%s AND state='attached' FOR UPDATE""",
        (file["id"], kb),
    )
    if (
        not binding
        or str(binding["version_id"]) != data.get("previous_version_id")
        or (etag(binding["etag"]) != data.get("membership_etag"))
    ):
        raise conflict()
    return file["id"], None


async def _supersede(conn: AsyncConnection, kb: UUID, file: UUID) -> None:
    # The last published generation is kept until the reader confirms its successor.
    await conn.execute(
        """UPDATE kb_jobs j SET state='superseded',updated_at=now(),claim=NULL
        FROM kb_members m WHERE j.id=m.work_id AND j.id IS DISTINCT FROM m.published_id
        AND m.knowledge_id=%s AND m.file_id=%s""",
        (kb, file),
    )


async def accept(
    pool: AsyncConnectionPool,
    originals: Originals,
    actor: str,
    kb: UUID,
    op: UUID,
    token: UUID | None,
    data: Record,
    stream: BinaryIO,
    maximum: int,
) -> tuple[Record, bool]:
    domain = originals.domain
    key = originals.prefix + str(uuid4())
    async with access(pool, domain, kb, actor, "editor") as (conn, _):
        current = await _operation(conn, kb, actor, op, "upload")
        if not token:
            if not current or current["digest"] != digest(data):
                raise conflict()
            return (await operations(conn, kb, actor, [op]))[0], False
        if not current or current["token"] != token or not current["live"]:
            raise conflict()
        _, prior = await _predecessor(conn, domain, actor, kb, data)
        if not prior:
            await admit(conn, maximum, kb, size=data["size_bytes"])
            await conn.execute("INSERT INTO kb_objects(object_key) VALUES (%s)", (key,))
    if not prior:
        await originals.put(key, stream, data["size_bytes"], data["sha256"])
    async with access(pool, domain, kb, actor, "editor") as (conn, _):
        current = await _operation(conn, kb, actor, op, "upload")
        if not current or current["token"] != token or not current["live"]:
            raise conflict()
        file, previous = await _predecessor(conn, domain, actor, kb, data)
        if previous:
            work, canonical = previous["work_id"], previous["operation_id"]
        else:
            if prior or not await one(
                conn,
                """SELECT 1 FROM kb_objects WHERE object_key=%s
                  AND retired_at IS NULL AND created_at>clock_timestamp()-interval '2 hours' FOR UPDATE""",
                (key,),
            ):
                raise conflict()
            await admit(conn, maximum, kb, size=data["size_bytes"])
            if file is None:
                # Reserve the identity even after the retention sweep removes its last byte.
                await conn.execute(
                    """INSERT INTO kb_commands(domain,actor,key,digest,result) VALUES (%s,%s,%s,%s,'{}')""",
                    (domain, actor, "origin/" + digest(data["external_id"]), digest(data)),
                )
                result = await required(
                    conn,
                    """INSERT INTO kb_files(domain,origin,actor,external_id)
                    VALUES (%s,%s,%s,%s) RETURNING id""",
                    (domain, kb, actor, data["external_id"]),
                )
                file = result["id"]
            else:
                await _supersede(conn, kb, file)
            version = uuid4()
            await conn.execute(
                """INSERT INTO kb_versions
                (id,file_id,source_version,filename,media_type,size_bytes,sha256,object_key)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                (
                    version,
                    file,
                    data["source_version"],
                    data["filename"],
                    data["media_type"],
                    data["size_bytes"],
                    data["sha256"],
                    key,
                ),
            )
            work, canonical = await enqueue(conn, kb, file, version, uuid4()), op
        await conn.execute(
            """UPDATE kb_operations SET token=NULL,deadline=NULL,work_id=%s,
              canonical_id=%s,digest=%s WHERE knowledge_id=%s AND actor=%s AND operation_id=%s""",
            (work, canonical, digest(data), kb, actor, op),
        )
        return (await operations(conn, kb, actor, [op]))[0], not previous


async def reindex(
    conn: AsyncConnection, actor: str, kb: UUID, op: UUID, file: UUID, data: Record, maximum: int
) -> tuple[Record, bool]:
    current = await _operation(conn, kb, actor, op, "reindex")
    if current:
        if current["digest"] != digest(data):
            raise conflict()
    else:
        binding = await one(
            conn,
            """SELECT * FROM kb_members WHERE knowledge_id=%s AND file_id=%s
            AND state='attached' FOR UPDATE""",
            (kb, file),
        )
        if not binding:
            raise missing()
        if (
            etag(binding["etag"]) != data["membership_etag"]
            or str(binding["version_id"]) != data["version_id"]
        ):
            raise conflict()
        job = await one(conn, "SELECT state FROM kb_jobs WHERE id=%s", (binding["work_id"],))
        if not job or job["state"] not in ("published", "failed"):
            raise conflict()
        await admit(conn, maximum, kb, version=binding["version_id"])
        await _supersede(conn, kb, file)
        work = await enqueue(conn, kb, file, binding["version_id"], binding["etag"])
        await conn.execute(
            """INSERT INTO kb_operations
            (knowledge_id,actor,operation_id,canonical_id,kind,work_id,digest)
            VALUES (%s,%s,%s,%s,'reindex',%s,%s)""",
            (kb, actor, op, op, work, digest(data)),
        )
    return (await operations(conn, kb, actor, [op]))[0], not current
