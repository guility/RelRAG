"""Primary-only ACL, command receipts and membership catalogue."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID, uuid4

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from relrag.application.knowledge import (
    PAGE,
    ROLES,
    Record,
    Rejected,
    base,
    conflict,
    denied,
    digest,
    etag,
    match,
    membership,
    missing,
    receipt,
    unavailable,
)
from relrag.infrastructure.knowledge.durability import confirm


async def one(conn: AsyncConnection, sql: Any, args: Any = ()) -> Record | None:
    async with conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(sql, args)
        return await cur.fetchone()


async def required(conn: AsyncConnection, sql: Any, args: Any) -> Record:
    row = await one(conn, sql, args)
    if row is None:
        raise unavailable()
    return row


async def many(conn: AsyncConnection, sql: Any, args: Any) -> list[Record]:
    async with conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(sql, args)
        return await cur.fetchall()


async def lock(conn: AsyncConnection, name: object) -> None:
    await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (str(name),))


async def _complete(conn: AsyncConnection, domain: str, kb: UUID | str, *, wait: bool) -> None:
    """A committed access change survives the writer losing its HTTP connection."""
    if wait:
        await conn.execute("SET LOCAL lock_timeout = '10s'")
        await lock(conn, kb)
    else:
        ready = await required(
            conn, "SELECT pg_try_advisory_xact_lock(hashtextextended(%s,0)) AS ok", (str(kb),)
        )
        if not ready["ok"]:
            raise unavailable()
    await conn.execute(
        "DELETE FROM kb_commands WHERE domain=%s AND actor='' AND key=%s", (domain, f"fence/{kb}")
    )


async def authorize(
    conn: AsyncConnection,
    domain: str,
    kb: UUID | str,
    actor: str,
    level: str = "viewer",
    *,
    exclusive: bool = False,
) -> Record:
    # A waiting writer fences fresh reads while existing responses finish sending.
    if exclusive:
        # Never let an unauthorized writer queue a revocation barrier. Recheck
        # the role after acquisition in case another writer committed meanwhile.
        policy = await one(
            conn, "SELECT grants FROM kb_base WHERE id=%s AND domain=%s", (kb, domain)
        )
        if not policy or policy["grants"].get(actor) not in ROLES[ROLES.index(level) :]:
            raise denied()
        intent = await required(
            conn, "SELECT pg_try_advisory_xact_lock(hashtextextended(%s,1)) AS ok", (str(kb),)
        )
        if not intent["ok"]:
            raise unavailable()
    else:
        acquired = await one(
            conn,
            "SELECT pg_try_advisory_xact_lock_shared(hashtextextended(%s,0)) AS ok",
            (str(kb),),
        )
        if not acquired or not acquired["ok"]:
            raise unavailable()
    row = await one(
        conn,
        """SELECT b.*, EXISTS (
            SELECT 1 FROM kb_commands WHERE domain=b.domain AND actor='' AND key='fence/'||b.id::text
        ) AS pending FROM kb_base b WHERE b.id=%s AND b.domain=%s""",
        (kb, domain),
    )
    if not row:
        raise missing()
    if row["grants"].get(actor) not in ROLES[ROLES.index(level) :]:
        raise denied()
    if row["pending"]:
        await _complete(conn, domain, kb, wait=False)
    await confirm(conn)
    return row


@asynccontextmanager
async def access(
    pool: AsyncConnectionPool,
    domain: str,
    kb: UUID,
    actor: str,
    level: str = "viewer",
    *,
    exclusive: bool = False,
    reading: bool = False,
) -> AsyncIterator[tuple[AsyncConnection, Record]]:
    async with pool.connection() as conn:
        row = await authorize(conn, domain, kb, actor, level, exclusive=exclusive)
        yield conn, row
        if exclusive:
            # Commit the new policy or tombstone and the unacknowledged barrier
            # in the same transaction. A surviving client can finish the drain.
            await record(conn, domain, "", f"fence/{kb}", str(row["revision"]), {})
            await conn.commit()
            await confirm(conn)
            await _complete(conn, domain, kb, wait=True)
        if not reading:
            await conn.commit()
            await confirm(conn)


async def previous(
    conn: AsyncConnection, domain: str, actor: str, key: str, payload: object
) -> Record | None:
    await lock(conn, digest([domain, actor, key]))
    row = await one(
        conn,
        "SELECT * FROM kb_commands WHERE domain=%s AND actor=%s AND key=%s",
        (domain, actor, key),
    )
    if row:
        if row["digest"] != digest(payload):
            raise conflict()
        return dict(row["result"])
    return None


async def record(
    conn: AsyncConnection, domain: str, actor: str, key: str, payload: object, result: Record
) -> None:
    await conn.execute(
        "INSERT INTO kb_commands VALUES (%s,%s,%s,%s,%s)",
        (domain, actor, key, digest(payload), Jsonb(result)),
    )


async def create(
    conn: AsyncConnection, domain: str, actor: str, key: str, data: Record
) -> tuple[Record, bool]:
    prior = await previous(conn, domain, actor, key, data)
    if prior:
        return await authorize(conn, domain, prior["knowledge_id"], actor), False
    row = await required(
        conn,
        "INSERT INTO kb_base(domain,name,grants) VALUES (%s,%s,%s) RETURNING *",
        (domain, data["name"], Jsonb({actor: "admin"})),
    )
    await record(conn, domain, actor, key, data, base(row, actor))
    await conn.commit()
    await confirm(conn)
    return row, True


async def change(conn: AsyncConnection, row: Record, condition: str | None, data: Record) -> Record:
    match(condition, row["revision"])
    return await required(
        conn,
        """UPDATE kb_base SET revision=gen_random_uuid(), grants=%s,
                         retention_days=%s WHERE id=%s RETURNING *""",
        (
            Jsonb(data.get("grants", row["grants"])),
            data.get("retention_days", row["retention_days"]),
            row["id"],
        ),
    )


async def catalogue(conn: AsyncConnection, domain: str, actor: str, cursor: UUID | None) -> Record:
    candidates = await many(
        conn,
        """SELECT id,pg_try_advisory_xact_lock_shared(hashtextextended(id::text,0)) AS ok
            FROM (SELECT id FROM kb_base WHERE domain=%s AND grants ? %s
                  AND (%s::uuid IS NULL OR id>%s) ORDER BY id LIMIT %s) page""",
        (domain, actor, cursor, cursor, PAGE + 1),
    )
    if any(not item["ok"] for item in candidates):
        raise unavailable()
    # A revocation could have committed between the first snapshot and the
    # successful lock attempt. Only return rows visible after the locks.
    rows = await many(
        conn,
        """SELECT b.*, EXISTS (SELECT 1 FROM kb_commands WHERE domain=b.domain AND actor=''
               AND key='fence/'||b.id::text) AS pending
           FROM kb_base b WHERE id=ANY(%s::uuid[]) AND domain=%s AND grants ? %s ORDER BY id""",
        ([item["id"] for item in candidates], domain, actor),
    )
    if len(rows) != len(candidates):
        raise unavailable()
    for row in rows:
        if row["pending"]:
            await _complete(conn, domain, row["id"], wait=False)
    await confirm(conn)
    return {
        "items": [base(r, actor) for r in rows[:PAGE]],
        "next_cursor": str(rows[PAGE - 1]["id"]) if len(rows) > PAGE else None,
    }


_MEMBERS = """
    SELECT m.knowledge_id,m.file_id,m.version_id,m.etag,m.state AS binding,m.deletion_id,m.expires_at,
           m.published_id,p.version_id AS published_version,b.generation,v.filename,v.source_version,
           f.origin,f.actor,f.external_id,j.state,j.updated_at,j.attempt,j.next_attempt_at
    FROM kb_members m JOIN kb_base b ON b.id=m.knowledge_id JOIN kb_files f ON f.id=m.file_id
      JOIN kb_versions v ON v.id=m.version_id JOIN kb_jobs j ON j.id=m.work_id
      LEFT JOIN kb_jobs p ON p.id=m.published_id
    WHERE m.knowledge_id=%s AND m.state=%s AND (m.expires_at IS NULL OR m.expires_at>clock_timestamp())
"""


async def files(
    conn: AsyncConnection,
    row: Record,
    actor: str,
    state: str = "attached",
    cursor: UUID | None = None,
    file: UUID | None = None,
) -> Record:
    args = (row["id"], state, cursor, cursor, file, file, PAGE + 1)
    rows = await many(
        conn,
        _MEMBERS
        + """AND (%s::uuid IS NULL OR m.file_id>%s)
                      AND (%s::uuid IS NULL OR m.file_id=%s) ORDER BY m.file_id LIMIT %s""",
        args,
    )
    await confirm(conn)
    items = [membership(r, actor, row["grants"][actor]) for r in rows[:PAGE]]
    if file:
        if not items:
            raise missing()
        return items[0]
    return {"items": items, "next_cursor": items[-1]["file_id"] if len(rows) > PAGE else None}


async def operations(conn: AsyncConnection, kb: UUID, actor: str, ids: list[UUID]) -> list[Record]:
    rows = await many(
        conn,
        """
        SELECT o.knowledge_id,o.operation_id,o.kind,o.canonical_id,
          COALESCE(j.state,CASE WHEN o.token IS NULL THEN 'withdrawn' ELSE 'receiving' END) AS state,
          COALESCE(j.updated_at,o.started_at) AS updated_at,
          j.file_id,j.version_id,j.accepted_at,j.published_at,j.generation_id,j.attempt,j.next_attempt_at,v.sha256
        FROM kb_operations o LEFT JOIN kb_jobs j ON j.id=o.work_id LEFT JOIN kb_versions v ON v.id=j.version_id
        WHERE o.knowledge_id=%s AND o.actor=%s AND o.operation_id=ANY(%s)
          AND (o.token IS NULL OR o.deadline>clock_timestamp())
    """,
        (kb, actor, ids),
    )
    await confirm(conn)
    by_id = {r["operation_id"]: receipt(r) for r in rows}
    return [
        by_id.get(
            key,
            {
                "operation_id": str(key),
                "error": {"code": "NOT_FOUND", "message": "Operation unavailable"},
            },
        )
        for key in ids
    ]


async def admit(
    conn: AsyncConnection, maximum: int, kb: UUID, *, size: int = 0, version: UUID | None = None
) -> None:
    # Coordinate admission across API processes within the same storage domain.
    current = await required(conn, "SELECT domain FROM kb_base WHERE id=%s", (kb,))
    domain = current["domain"]
    await lock(conn, "kb-admission/" + domain)
    budget = max(1, int(os.getenv("RELRAG_KB_QUEUE_BYTES", str(4 * 1024**3))))
    queued = await required(
        conn,
        """SELECT count(*) AS jobs,coalesce(sum(size_bytes),0)
                    + coalesce((SELECT size_bytes FROM kb_versions WHERE id=%s),%s) AS bytes
            FROM (SELECT v.size_bytes FROM kb_jobs j JOIN kb_versions v ON v.id=j.version_id
                JOIN kb_base b ON b.id=j.knowledge_id
                WHERE b.domain=%s AND j.state IN ('accepted','processing','indexing','awaiting_publication')
                LIMIT %s) active""",
        (version, size, domain, maximum),
    )
    if queued["jobs"] >= maximum or queued["bytes"] > budget:
        raise Rejected(429, "RATE_LIMITED", "Ingestion queue full")


async def enqueue(conn: AsyncConnection, kb: UUID, file: UUID, version: UUID, tag: UUID) -> UUID:
    work = uuid4()
    await conn.execute(
        """INSERT INTO kb_jobs(id,knowledge_id,file_id,version_id,etag)
                         VALUES (%s,%s,%s,%s,%s)""",
        (work, kb, file, version, tag),
    )
    await conn.execute(
        """INSERT INTO kb_members(knowledge_id,file_id,version_id,etag,work_id)
        VALUES (%s,%s,%s,%s,%s) ON CONFLICT (knowledge_id,file_id) DO UPDATE SET
        version_id=EXCLUDED.version_id,work_id=EXCLUDED.work_id,etag=EXCLUDED.etag,
        state='attached',deletion_id=NULL,expires_at=NULL""",
        (kb, file, version, tag, work),
    )
    return work


async def original(conn: AsyncConnection, kb: UUID, file: UUID, version: UUID) -> Record:
    result = await one(
        conn,
        """SELECT v.object_key,v.sha256,v.size_bytes
        FROM kb_members m LEFT JOIN kb_jobs j ON j.id=m.published_id
        JOIN kb_versions v ON v.file_id=m.file_id AND v.id IN (m.version_id,j.version_id)
        WHERE m.knowledge_id=%s AND m.file_id=%s AND m.state='attached' AND v.id=%s""",
        (kb, file, version),
    )
    if not result:
        raise missing()
    await confirm(conn)
    return result


async def revise(
    conn: AsyncConnection,
    domain: str,
    actor: str,
    kb: UUID,
    file: UUID,
    key: str,
    action: str,
    data: Record,
    condition: str | None,
    maximum: int,
) -> Record:
    # Serialize last-detach decisions across *different* knowledge bases.
    source = data.get("source_knowledge_id")
    if source:
        await authorize(conn, domain, source, actor, "editor")
    payload = [action, str(file), data, condition]
    prior = await previous(conn, domain, actor, key, payload)
    if prior and action == "detach":
        return prior
    if not await one(
        conn, "SELECT 1 FROM kb_files WHERE id=%s AND domain=%s FOR UPDATE", (file, domain)
    ):
        raise missing()
    binding = await one(
        conn, "SELECT * FROM kb_members WHERE knowledge_id=%s AND file_id=%s FOR UPDATE", (kb, file)
    )
    attached = binding and binding["state"] == "attached"
    if prior:
        if not binding or not attached or prior["etag"] != etag(binding["etag"]):
            raise conflict()
    elif action == "attach":
        source_row = await one(
            conn,
            """SELECT version_id FROM kb_members
            WHERE knowledge_id=%s AND file_id=%s AND state='attached'""",
            (source, file),
        )
        if not source_row:
            raise missing()
        if str(source_row["version_id"]) != data["version_id"] or (
            binding and (not attached or binding["version_id"] != source_row["version_id"])
        ):
            raise conflict()
        if not binding:
            await admit(conn, maximum, kb, version=source_row["version_id"])
            await enqueue(conn, kb, file, source_row["version_id"], uuid4())
    elif action == "restore":
        if (
            not binding
            or attached
            or str(binding["deletion_id"]) != data["deletion_id"]
            or not await one(
                conn,
                "SELECT 1 FROM kb_members WHERE deletion_id=%s AND expires_at>clock_timestamp()",
                (binding["deletion_id"],),
            )
        ):
            raise conflict()
        await admit(conn, maximum, kb, version=binding["version_id"])
        await enqueue(conn, kb, file, binding["version_id"], uuid4())
    else:
        if not binding or not attached:
            raise missing()
        match(condition, binding["etag"])
        result = await files(
            conn,
            kb_row := await required(conn, "SELECT * FROM kb_base WHERE id=%s", (kb,)),
            actor,
            file=file,
        )
        await conn.execute(
            """UPDATE kb_jobs SET state='withdrawn',updated_at=now(),claim=NULL
            WHERE knowledge_id=%s AND file_id=%s AND state NOT IN ('withdrawn','superseded')""",
            (kb, file),
        )
        await conn.execute("UPDATE kb_base SET generation=gen_random_uuid() WHERE id=%s", (kb,))
        if await one(
            conn,
            """SELECT 1 FROM kb_members
                     WHERE file_id=%s AND knowledge_id<>%s AND state='attached'""",
            (file, kb),
        ):
            await conn.execute(
                "DELETE FROM kb_members WHERE knowledge_id=%s AND file_id=%s", (kb, file)
            )
            result = {
                k: v for k, v in result.items() if k not in ("source", "publication", "progress")
            }
            result.update(state="detached", etag=etag(uuid4()))
        else:
            await conn.execute(
                """UPDATE kb_members SET state='retained',published_id=NULL,
                etag=gen_random_uuid(),deletion_id=gen_random_uuid(),
                expires_at=clock_timestamp()+make_interval(days=>%s) WHERE knowledge_id=%s AND file_id=%s""",
                (kb_row["retention_days"], kb, file),
            )
            result = await files(conn, kb_row, actor, "retained", file=file)
        await record(conn, domain, actor, key, payload, result)
        return result
    row = await required(conn, "SELECT * FROM kb_base WHERE id=%s", (kb,))
    result = await files(conn, row, actor, file=file)
    if not prior:
        await record(conn, domain, actor, key, payload, {"etag": result["etag"]})
    return result
