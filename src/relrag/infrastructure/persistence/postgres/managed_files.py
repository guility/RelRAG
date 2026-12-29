"""Visibility of Open WebUI uploads in otherwise public search indexes."""

from typing import Any
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.sql import SQL, Composable

# Include legacy uploads and files temporarily left without a KB membership.
# Keep the restriction on the document, since packs can be reused across uploads.
MANAGED_FILE = """lf.metadata ?| ARRAY[
    'OpenWebUI-File-Id', 'OpenWebUI-User-Id', 'OpenWebUI-Knowledge-Id', 'OpenWebUI-Knowledge-Ids'
]"""


def unmanaged_document(*, pack: bool, allow_alias: bool = True) -> str:
    """A public alias authorizes only its own collection, never the managed alias."""
    document = SQL("p.document_id") if pack else SQL("document.id")
    managed = SQL(MANAGED_FILE)
    ordinary = SQL(
        "NOT EXISTS (SELECT 1 FROM logical_file lf WHERE lf.document_id = {} AND {})"
    ).format(document, managed)
    if not allow_alias:
        return ordinary.as_string()
    linked = SQL(
        "AND EXISTS (SELECT 1 FROM pack_collection pc WHERE pc.pack_id=p.id "
        "AND pc.collection_id=lf.collection_id)"
    ) if pack else SQL("")
    return SQL("""({ordinary} OR EXISTS (
        SELECT 1 FROM logical_file lf
        WHERE lf.document_id = {document} AND lf.collection_id = ANY(%s) {linked}
          AND lf.state = 'ready' AND lf.deleted_at IS NULL AND NOT COALESCE(({managed}), false)
          AND NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone t
              WHERE t.external_ref_id = lf.external_ref_id AND t.domain = lf.domain
              AND t.collection_id = lf.collection_id)))""").format(
        ordinary=ordinary, document=document, linked=linked, managed=managed
    ).as_string()


async def read_file(
    conn: AsyncConnection, collection_id: UUID, file_reference: str, view: str, delegated: bool
) -> tuple[Any, ...] | None:
    """Bind delegated reads to the exact external reference. Hide managed rows otherwise."""
    visibility: Composable
    references: tuple[str, ...]
    if delegated:
        visibility = SQL("lf.external_ref_id = %s")
        references = (file_reference,)
    else:
        visibility = SQL(
            "(lf.external_ref_id = %s OR lf.id::text = %s) "
            "AND NOT COALESCE(({}), false)"
        ).format(SQL(MANAGED_FILE))
        references = (file_reference, file_reference)
    field = {
        "status": SQL("NULL"),
        "preview": SQL("lf.preview"),
    }.get(view, SQL("coalesce(d.content, lf.extraction->>'text')"))
    cursor = await conn.execute(
        SQL("""
        SELECT {field}, lf.state, ev.state, lf.preview IS NOT NULL,
               lf.extraction IS NOT NULL OR d.id IS NOT NULL, d.id, lf.id
        FROM logical_file lf
        LEFT JOIN document d ON d.id = lf.document_id AND d.deleted_at IS NULL
        LEFT JOIN LATERAL (
            SELECT state FROM s3_event_inbox e WHERE e.domain=lf.domain
              AND e.bucket=lf.source_bucket AND e.object_path=lf.source_key
              AND e.source_version_id IN (lf.source_version_id, 'v_' || lf.source_version_id)
              AND NOT e.is_directory
              AND e.event_type='create' ORDER BY id DESC LIMIT 1
        ) ev ON true
        WHERE lf.collection_id = %s
          AND {visibility}
          AND lf.deleted_at IS NULL
          AND NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone t
              WHERE t.collection_id=lf.collection_id AND t.domain=lf.domain
              AND t.external_ref_id=lf.external_ref_id)
          AND ((lf.state IN ('pending','failed') AND lf.document_id IS NULL)
            OR (lf.state='ready' AND EXISTS (
              SELECT 1 FROM pack p JOIN pack_collection pc ON pc.pack_id=p.id
              WHERE p.document_id=d.id AND p.deleted_at IS NULL
                AND pc.collection_id=lf.collection_id)))
        ORDER BY (lf.external_ref_id = %s) DESC, lf.created_at DESC LIMIT 1
        """).format(field=field, visibility=visibility).as_string(),
        (collection_id, *references, file_reference),
    )
    return await cursor.fetchone()
