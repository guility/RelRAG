"""Recovery is per confirmed batch, never an unverified prefix of the input."""

import asyncio
from collections import Counter
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.application.use_cases.document.load_document import IndexSource, SourceConflict
from relrag.config import get_settings
from relrag.domain.entities import Configuration
from relrag.domain.value_objects import ChunkingStrategy
from relrag.infrastructure.embedding.openai_provider import OpenAIEmbeddingProvider


def make_provider(concurrency=1):
    result = OpenAIEmbeddingProvider(
        "http://localhost", "test", "giga-embeddings", batch_size=2, concurrency=concurrency,
    )
    result._batch = AsyncMock(side_effect=encode)
    return result


def encode(batch):
    return [[float(text)] * 1024 for text in batch]


@pytest.fixture
def checkpoint(monkeypatch):
    from relrag.infrastructure.persistence.postgres.embedding_batches import (
        PostgresEmbeddingBatches,
    )

    settings = get_settings()
    monkeypatch.setattr(settings, "embedding_model_revision", "pinned")
    monkeypatch.setattr(settings, "embedding_dimensions", 1024)
    monkeypatch.setattr(settings, "embedding_provider", "openai")
    saved = {}
    scope = b"scope"

    async def execute(sql, params):
        if "INSERT INTO s3_embedding_batch" in sql:
            saved[params["start"]] = (params["input"], params["payload"], params["checksum"])
            return SimpleNamespace(rowcount=1)
        rows = [(scope, pos, *value) for pos, value in saved.items()]
        return SimpleNamespace(fetchall=AsyncMock(return_value=rows or [(scope, None, None, None, None)]))

    conn = SimpleNamespace(execute=AsyncMock(side_effect=execute))

    @asynccontextmanager
    async def connection():
        yield conn

    claim = (1, datetime.now(UTC))
    source = IndexSource(uuid4(), "v1", b"a" * 32, ingest_claim=claim)
    config = Configuration(uuid4(), ChunkingStrategy.RECURSIVE, "giga-embeddings", 1024, 128, 8)
    pool, collection = SimpleNamespace(connection=connection), uuid4()

    def make():
        return PostgresEmbeddingBatches(pool, source, collection, "worker", config)

    return make, saved, conn


async def test_killed_worker_resumes_from_confirmed_batches_only(checkpoint):
    make, saved, _ = checkpoint
    texts = list("1234567")
    first = make_provider()
    first._batch.side_effect = [encode(texts[:2]), encode(texts[2:4]), asyncio.CancelledError()]
    with pytest.raises(asyncio.CancelledError):
        await first.embed(texts, checkpoint=make())
    assert list(saved) == [0, 2]
    retried, progress = make_provider(3), make()
    assert await retried.embed(texts, checkpoint=progress) == encode(texts)
    assert Counter(i for call in retried._batch.await_args_list for i in call.args[0]) == Counter("567")
    assert progress.reused == 4


async def test_resume_checks_input_and_stored_payload(checkpoint):
    make, saved, _ = checkpoint
    provider = make_provider()
    await provider.embed(list("123456"), checkpoint=make())
    key, data, checksum = saved[0]
    saved[0] = key, bytes(len(data)), checksum
    provider._batch.reset_mock()
    result = await provider.embed(list("124356"), checkpoint=make())
    assert result == encode(list("124356"))
    assert [item.args[0] for item in provider._batch.await_args_list] == [list("12"), list("43")]


@pytest.mark.parametrize("bad", [[], [[1.0]], [[float("nan")] * 1024] * 2])
async def test_invalid_results_are_never_confirmed(checkpoint, bad):
    make, saved, _ = checkpoint
    provider = make_provider()
    provider._batch.side_effect = [bad]
    with pytest.raises(ValueError):
        await provider.embed(list("1234"), checkpoint=make())
    assert not saved


async def test_lease_loss_during_batch_cannot_confirm(checkpoint):
    make, saved, conn = checkpoint
    provider = make_provider()

    async def late(batch):
        conn.execute.side_effect = None
        conn.execute.return_value = SimpleNamespace(rowcount=0)
        return encode(batch)

    provider._batch.side_effect = late
    with pytest.raises(SourceConflict):
        await provider.embed(list("1234"), checkpoint=make())
    assert not saved and provider._batch.await_count == 1


async def test_no_sql_for_small_or_unpinned_inputs(checkpoint, monkeypatch):
    make, _, conn = checkpoint
    provider = make_provider()
    assert await provider.embed(["1"], checkpoint=make()) == encode(["1"])
    monkeypatch.setattr(get_settings(), "embedding_model_revision", "")
    assert await provider.embed(list("123"), checkpoint=make()) == encode(list("123"))
    conn.execute.assert_not_called()
