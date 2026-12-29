"""Late extraction must not resurrect a deleted or detached upload."""

import os
from contextlib import asynccontextmanager
from types import SimpleNamespace

import psycopg
import pytest
from tests.unit.test_manifest_registration import make_upload

from relrag.infrastructure.document_parsers.base import ParseResult
from relrag.infrastructure.s3_ingestion.extraction import stage
from relrag.infrastructure.s3_ingestion.registration import scan

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("state", ["pending", "failed"])
async def test_registered_reference_survives_replay_and_late_extraction(state):
    if not os.getenv("RELRAG_TEST_PG_DSN"):
        pytest.skip("requires an isolated PostgreSQL test database")
    worker, manifest, key = make_upload()
    async with await psycopg.AsyncConnection.connect(os.environ["RELRAG_TEST_PG_DSN"]) as conn:
        await conn.execute("""
            CREATE TEMP TABLE logical_file (
                id uuid PRIMARY KEY, domain text, source_bucket text, source_key text,
                source_version_id text, external_ref_id text UNIQUE, display_name text,
                collection_id uuid, blob_key text, content_sha256 bytea, metadata jsonb,
                state text, created_at timestamptz, updated_at timestamptz, document_id uuid,
                extraction jsonb, preview bytea, UNIQUE(domain,source_bucket,source_key,source_version_id));
            CREATE TEMP TABLE s3_event_inbox (
                id bigserial, domain text, bucket text, object_path text, source_version_id text,
                event_type text, is_directory boolean DEFAULT false, state text,
                bulk boolean DEFAULT false, next_attempt_at timestamptz);
            CREATE TEMP TABLE s3_external_file_tombstone (external_ref_id text);
            CREATE TEMP TABLE s3_blob (
                domain text, blob_key text, content_sha256 bytea, byte_size bigint,
                content_type text, created_at timestamptz, UNIQUE(domain,content_sha256));
        """)

        @asynccontextmanager
        async def connection():
            yield conn

        worker.pool = SimpleNamespace(connection=connection)
        await conn.execute(
            """INSERT INTO s3_event_inbox (domain,bucket,object_path,source_version_id,event_type,state)
               VALUES ('public','ingress',%s,'v_version','create',%s)""",
            (key, state),
        )
        ref = manifest["external_ref_id"]
        await conn.execute("INSERT INTO s3_external_file_tombstone VALUES (%s)", (ref,))
        await scan(worker, 0)
        assert not await (await conn.execute("SELECT 1 FROM logical_file")).fetchone()
        await conn.execute("DELETE FROM pg_temp.s3_external_file_tombstone")
        assert await scan(worker, 0) == 1
        assert await scan(worker, 0) == 0
        result = await conn.execute(
            "SELECT id,state,document_id,source_version_id FROM logical_file"
        )
        row = await result.fetchone()
        assert row[1:] == (state, None, "version")
        assert await (await conn.execute("SELECT state FROM s3_event_inbox")).fetchone() == (state,)

        async def extract():
            return await stage(
                conn,
                domain="public",
                bucket="ingress",
                key=key,
                version="version",
                ref=ref,
                name=manifest["filename"],
                collection=worker.collection_id,
                blob=manifest["blob_key"],
                digest=bytes.fromhex(manifest["sha256"]),
                metadata=manifest["metadata"],
                parsed=ParseResult("late text", {}),
                size=12,
                mime="text/plain",
            )

        await conn.execute("""UPDATE pg_temp.logical_file SET state='soft_deleted',metadata='{}'""")
        assert await extract() is None
        assert await scan(worker, 0) == 0
        result = await conn.execute("SELECT id,state,extraction FROM logical_file")
        assert await result.fetchall() == [(row[0], "soft_deleted", None)]
        await conn.execute("UPDATE pg_temp.logical_file SET state='pending'")
        assert await extract() == row[0]
        result = await conn.execute("SELECT metadata,extraction->>'text' FROM logical_file")
        assert await result.fetchall() == [({}, "late text")]
