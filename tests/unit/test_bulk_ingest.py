"""Clinical upload windows must preserve document boundaries, leases and ordering."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.infrastructure.s3_ingestion.bulk import Cohort, embed_many
from relrag.infrastructure.s3_ingestion.hints import accept


async def test_coalesce_preserves_order_and_flushes_tail():
    caller = AsyncMock(side_effect=lambda batch: [n * 2 for n in batch])
    queue = Cohort(caller, 4, 0.01)
    assert await asyncio.gather(*(queue.submit(i) for i in range(5))) == [0, 2, 4, 6, 8]
    assert [len(c.args[0]) for c in caller.await_args_list] == [4, 1]


async def test_failure_never_marks_other_rows_as_ready():
    caller = AsyncMock(side_effect=RuntimeError("rollback"))
    queue = Cohort(caller, 2, 0.01)
    failures = await asyncio.gather(queue.submit(1), queue.submit(2), return_exceptions=True)
    assert all(isinstance(f, RuntimeError) for f in failures)
    caller.side_effect = lambda rows: rows
    assert await queue.submit(3) == 3


async def test_cross_document_vectors_use_one_request_and_reject_short_response():
    provider = AsyncMock()
    provider.embed.return_value = [[0.1], [0.2], [0.3]]
    assert await embed_many(provider, [["A"], ["B", "C"]]) == [[[0.1]], [[0.2], [0.3]]]
    provider.embed.assert_awaited_once_with(["A", "B", "C"])
    with pytest.raises(ValueError):
        await embed_many(provider, [["A"]])


async def test_hints_only_allow_immutable_manifest_refs(monkeypatch):
    worker = SimpleNamespace(
        domain=SimpleNamespace(ingress_bucket="bucket"), s3=SimpleNamespace(), wake=asyncio.Event()
    )
    for invalid in ["../../x", "bad.json", ""]:
        with pytest.raises(ValueError):
            await accept(worker, invalid)
    ref = str(uuid4())
    worker.s3.list_object_versions = lambda **kwargs: {
        "Versions": [
            {"IsLatest": True, "Key": kwargs["Prefix"], "VersionId": "current"},
            {"IsLatest": False, "Key": kwargs["Prefix"], "VersionId": "previous"},
        ]
    }
    insert = AsyncMock()
    monkeypatch.setattr("relrag.infrastructure.s3_ingestion.hints._enqueue", insert)
    await accept(worker, ref)
    insert.assert_awaited_once_with(
        worker, [(f"__relrag_refs/openwebui/{ref}.json", "current")], bulk=True
    )
    assert worker.wake.is_set()
