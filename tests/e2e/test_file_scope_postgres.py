"""Point RELRAG_TEST_PG_DSN at a test database with vector and pg_trgm.

All fixtures are temporary tables visible only in this transaction.
"""

import os
from uuid import uuid4

import psycopg
import pytest

from relrag.config import get_settings
from relrag.infrastructure.persistence.postgres.chunk_repository import PostgresChunkRepository
from relrag.infrastructure.persistence.postgres.document_repository import (
    PostgresDocumentRepository,
)

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("dimensions", [1024, 2048])
async def test_scoped_search_with_identical_uploads(dimensions):
    if not os.getenv("RELRAG_TEST_PG_DSN"):
        pytest.skip("requires an isolated pgvector test database")
    async with await psycopg.AsyncConnection.connect(os.environ["RELRAG_TEST_PG_DSN"]) as conn:
        await conn.execute("""
            CREATE TEMP TABLE configuration (id int, embedding_dimensions int, embedding_model text);
            CREATE TEMP TABLE collection (id uuid, configuration_id int, text_search_config text, deleted_at date);
            CREATE TEMP TABLE document (id uuid, deleted_at date, content text, source_hash bytea,
                created_at timestamp, updated_at timestamp);
            CREATE TEMP TABLE pack (id uuid, document_id uuid, embedding_space text, deleted_at date);
            CREATE TEMP TABLE pack_collection (pack_id uuid, collection_id uuid);
            CREATE TEMP TABLE chunk (id uuid, pack_id uuid, content text, embedding vector, source_location jsonb);
            CREATE TEMP TABLE property (document_id uuid, key text, value text);
            CREATE TEMP TABLE logical_file (id serial, domain text DEFAULT 'public', collection_id uuid,
                document_id uuid, state text DEFAULT 'ready', deleted_at date, updated_at int,
                external_ref_id text, display_name text, metadata jsonb);
            CREATE TEMP TABLE s3_external_file_tombstone (domain text, collection_id uuid, external_ref_id text);
        """)
        index = uuid4()
        await conn.execute("INSERT INTO configuration VALUES (1, %s, 'test')", (dimensions,))
        await conn.execute("INSERT INTO collection VALUES (%s, 1, 'simple', NULL)", (index,))
        query = [1.0] + [0.0] * (dimensions - 1)
        # The other document wins unrestricted top-1. The first document has three
        # aliases, with the requested upload neither the original nor the newest.
        doc, other = uuid4(), uuid4()
        for document, vector, text, ref in (
            (doc, query[::-1], "alpha beta", "first"),
            (other, query, "alpha", "other"),
        ):
            pack = uuid4()
            await conn.execute("INSERT INTO document VALUES (%s, NULL)", (document,))
            await conn.execute(
                "INSERT INTO pack VALUES (%s, %s, %s, NULL)",
                (pack, document, get_settings().embedding_space),
            )
            await conn.execute("INSERT INTO pack_collection VALUES (%s, %s)", (pack, index))
            await conn.execute(
                """INSERT INTO chunk VALUES (%s, %s, %s, %s::vector, '{"page":3}')""",
                (uuid4(), pack, text, vector),
            )
            await conn.execute(
                "INSERT INTO property VALUES (%s, 'external_ref_id', %s)", (document, ref)
            )
        await conn.execute(
            """
            INSERT INTO logical_file (collection_id, document_id, updated_at, external_ref_id, display_name, metadata)
            VALUES (%s, %s, 1, 'first', 'first.pdf', '{"OpenWebUI-Knowledge-Id":"elsewhere"}'),
                   (%s, %s, 2, 'chosen', 'chosen.pdf', '{"OpenWebUI-Knowledge-Ids":["kb"]}'),
                   (%s, %s, 3, 'latest', 'latest.pdf', '{"OpenWebUI-Knowledge-Id":"kb"}'),
                   (%s, %s, 4, 'other', 'other.pdf', '{"OpenWebUI-Knowledge-Id":"kb"}')
        """,
            (index, doc, index, doc, index, doc, index, other),
        )

        async def search(ref, mode="vector"):
            filters = {"knowledge_id": {"eq": "kb"}}
            if ref:
                filters["external_ref_id"] = {"eq": ref}
            return await PostgresChunkRepository(conn).search(
                query,
                collection_id=index,
                query_fts="alpha",
                property_filters=filters,
                allow_managed=True,
                retrieval_mode=mode,
                candidate_limit=1,
                limit=1,
            )

        assert (await search(None))[0]["document_id"] == other
        for mode in ("vector", "fts", "trigram", "hybrid"):
            for filters in (None, {"knowledge_id": "kb"}, {"external_ref_id": "chosen"}):
                assert not await PostgresChunkRepository(conn).search(
                    query, collection_id=index, query_fts="alpha", property_filters=filters,
                    retrieval_mode=mode, limit=1,
                )
            [hit] = await search("chosen", mode)
            assert hit["document_id"] == doc and hit["source_location"] == {"page": 3}
            assert hit["doc_props"]["external_ref_id"] == "chosen"
            assert hit["doc_props"]["source_file_name"] == "chosen.pdf"
            assert not await search("first", mode)
        await conn.execute(
            "INSERT INTO s3_external_file_tombstone VALUES ('public', %s, 'chosen')", (index,)
        )
        assert not await search("chosen")
        await conn.execute(
            "UPDATE pg_temp.logical_file SET deleted_at = CURRENT_DATE WHERE external_ref_id = 'latest'"
        )
        assert not await search("latest")

        # Ordinary S3 uploads in this same index must stay accessible.
        await conn.execute(
            "UPDATE pg_temp.logical_file SET metadata = '{}' WHERE external_ref_id = 'other'"
        )
        for mode in ("vector", "fts", "trigram", "hybrid"):
            [public] = await PostgresChunkRepository(conn).search(
                query, collection_id=index, query_fts="alpha", retrieval_mode=mode, limit=5,
            )
            assert public["document_id"] == other
        documents = PostgresDocumentRepository(conn)
        lower, upper = sorted((doc, other))
        for include_deleted in (False, True):
            for cursor, expected in ((None, [lower, upper]), (str(lower), [upper])):
                page, next_cursor = await documents.list(
                    cursor=cursor, include_deleted=include_deleted
                )
                assert [item.id for item in page] == expected
                assert next_cursor is None
        assert await documents.get_by_id(doc) is not None
        assert await documents.get_by_id(doc, public_collection=index) is None
        assert await documents.get_by_id(other, public_collection=index) is not None

        # Same bytes as a managed file. Only the ordinary, active alias is public.
        await conn.execute("""
            INSERT INTO logical_file (collection_id, document_id, updated_at, external_ref_id, display_name, metadata)
            VALUES (%s, %s, 0, NULL, 'ordinary.pdf', '{}')
        """, (index, doc))
        await conn.execute("INSERT INTO property VALUES (%s, 's3_key', 'managed-private-key')", (doc,))
        for mode in ("vector", "fts", "trigram", "hybrid"):
            hits = await PostgresChunkRepository(conn).search(
                query, collection_id=index, query_fts="alpha", retrieval_mode=mode, limit=5,
            )
            [alias] = [h for h in hits if h["document_id"] == doc]
            assert alias["doc_props"]["source_file_name"] == "ordinary.pdf"
            assert alias["doc_props"].get("external_ref_id") is None
            assert "managed-private-key" not in str(alias)
            for filters in ({"external_ref_id": "first"}, {"knowledge_id": "elsewhere"}):
                assert not await PostgresChunkRepository(conn).search(
                    query, collection_id=index, query_fts="alpha", property_filters=filters,
                    retrieval_mode=mode,
                )
        assert await documents.get_by_id(doc, public_collection=index)
        assert not await documents.get_by_id(doc, public_collection=uuid4())
        await conn.execute("UPDATE pg_temp.logical_file SET deleted_at=CURRENT_DATE WHERE display_name='ordinary.pdf'")
        assert not await documents.get_by_id(doc, public_collection=index)
        hits = await PostgresChunkRepository(conn).search(query, collection_id=index, query_fts="alpha")
        assert [h["document_id"] for h in hits] == [other]
