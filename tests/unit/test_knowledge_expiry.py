"""The worker may purge only a still-expired reference in its own S3 domain."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from relrag.infrastructure.s3_ingestion.knowledge_trash import expire_files


@pytest.mark.asyncio
@pytest.mark.parametrize("shared,keep,restored", [
    (False, False, False), (True, False, False), (False, True, False), (False, False, True),
])
async def test_purge_rechecks_deadline_and_shared_blob_under_lock(shared, keep, restored):
    pool = MagicMock()
    conn = pool.connection.return_value.__aenter__.return_value
    conn.transaction = MagicMock()
    file, doc = uuid4(), uuid4()
    row = (file, uuid4(), doc, "blobs/key", "public", "soft_deleted",
           "inbox", "__relrag_refs/openwebui/f.json", "v1", False, "f", keep)

    async def execute(sql, params):
        data = None
        if "SKIP LOCKED" in sql:
            assert "expires_at <=" in sql and "soft_deleted" in sql and "f.domain" in sql
            data = None if restored else row
        elif "DELETE FROM logical_file" in sql:
            data = (doc,)
        elif "SELECT 1 FROM logical_file" in sql and shared:
            data = (1,)
        return SimpleNamespace(fetchone=AsyncMock(return_value=data),
                               fetchall=AsyncMock(return_value=[(file, "blobs/key")]))

    conn.execute = AsyncMock(side_effect=execute)
    await expire_files(pool, "public")
    queries = " ".join(c.args[0] for c in conn.execute.await_args_list)
    assert ("DELETE FROM logical_file" in queries) is not restored
    assert ("s3_source_delete_outbox" in queries) is not restored
    assert ("s3_blob_delete_outbox" in queries) == (not shared and not keep and not restored)
    if not restored:
        assert "DELETE FROM document" in queries and "NOT EXISTS" in queries
        assert "hard_deleted" in queries
