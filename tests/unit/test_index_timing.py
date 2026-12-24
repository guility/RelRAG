"""Deterministic in-process checks for per-document measurements and privacy."""

import asyncio
import json
import logging
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from openai import DefaultAsyncHttpxClient

from relrag.application.index_timing import current, indexing_operation, measure
from relrag.infrastructure.embedding import openai_provider
from relrag.infrastructure.s3_ingestion.reindex import _wait_for_refresh


def summaries(caplog):
    return [
        json.loads(r.getMessage().removeprefix("index_timing "))
        for r in caplog.records
        if r.name == "relrag.application.index_timing"
    ]


def provider(monkeypatch, handler, **options):
    def transport(**kwargs):
        return DefaultAsyncHttpxClient(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(openai_provider, "DefaultAsyncHttpxClient", transport)
    return openai_provider.OpenAIEmbeddingProvider(
        "https://test.invalid/v1",
        "TEST_PRIVATE_KEY",
        "giga-embeddings",
        **options,
    )


def reply(i):
    return httpx.Response(200, json={"data": [{"index": 0, "embedding": [i, 2.0]}]})


async def test_retry_counts_http_attempts_and_response_bytes(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="relrag.application.index_timing")
    responses = [
        httpx.Response(429, headers={"retry-after-ms": "1"}, json={"message": "PRIVATE_BODY"}),
        reply(1.0),
    ]
    expected_bytes = sum(len(r.content) for r in responses)
    model = provider(monkeypatch, lambda _: responses.pop(0))
    async with model._client:
        with indexing_operation("s3", 31, attempt=2):
            assert await model.embed(["PRIVATE_TEXT"]) == [[1.0, 2.0]]
    (report,) = summaries(caplog)
    assert "PRIVATE" not in json.dumps(report)
    assert report["operation_id"] == "s3:31" and report["attempt"] == 2
    assert report["response_bytes"] == expected_bytes and report["http_retries"] == 1
    stages = report["stages_ms"]
    assert stages["http_headers"]["count"] == stages["http_body"]["count"] == 2
    assert stages["request"]["count"] == stages["sdk_decode"]["count"] == 1
    assert stages["slot"]["count"] == 1


async def test_parallel_requests_counted_separately_from_wall(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="relrag.application.index_timing")
    clock = [0.0]
    barrier = asyncio.Barrier(2)

    async def handle(req):
        await barrier.wait()
        clock[0] = 0.1
        return reply(float(json.loads(req.content)["input"][0]))

    model = provider(monkeypatch, handle, batch_size=1, concurrency=2)
    monkeypatch.setattr(openai_provider, "perf_counter", lambda: clock[0])
    monkeypatch.setattr("relrag.application.index_timing.perf_counter", lambda: clock[0])
    async with model._client:
        with indexing_operation("s3", 2):
            assert await model.embed(["1", "3"]) == [[1, 2], [3, 2]]
    (report,) = summaries(caplog)
    assert report["wall_ms"] == 100.0
    assert report["stages_ms"]["request"] == {
        "count": 2,
        "sum": 200,
        "p50": 100,
        "p95": 100,
        "max": 100,
    }


async def test_partial_failure_and_next_operation_are_isolated(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="relrag.application.index_timing")
    responses = [reply(1.0), httpx.Response(503, json={"message": "PRIVATE_FAILURE"}), reply(3.0)]
    model = provider(
        monkeypatch, lambda _: responses.pop(0), max_retries=0, batch_size=1, concurrency=1
    )
    async with model._client:
        with pytest.raises(openai_provider.EmbeddingsUnavailable), indexing_operation("s3", 9):
            await model.embed(["first", "second", "third"])
        assert current.get() is None
        with indexing_operation("s3", 9, attempt=2):
            assert await model.embed(["retry"]) == [[3, 2]]
    failed, recovered = summaries(caplog)
    assert failed["outcome"] == "failed" and recovered["outcome"] == "ok"
    assert failed["operation_id"] == recovered["operation_id"] == "s3:9"
    assert failed["stages_ms"]["request"]["count"] == 2
    assert recovered["stages_ms"]["request"]["count"] == 1
    assert "PRIVATE" not in json.dumps([failed, recovered])


async def test_nested_thread_timers_and_cancellation(caplog):
    caplog.set_level(logging.INFO, logger="relrag.application.index_timing")

    @measure("ocr")
    def ocr():
        return None

    async def run(n):
        with indexing_operation("s3", n):
            with measure("parse"):
                for _ in range(n):
                    await asyncio.to_thread(ocr)
            if n == 2:
                raise asyncio.CancelledError

    await asyncio.gather(run(1), run(2), return_exceptions=True)
    by_id = {r["operation_id"]: r for r in summaries(caplog)}
    assert by_id["s3:1"]["stages_ms"]["ocr"]["count"] == 1
    assert by_id["s3:2"]["stages_ms"]["ocr"]["count"] == 2
    assert by_id["s3:2"]["outcome"] == "cancelled"


async def test_reindex_queue_uses_db_clock_without_including_poll_delay(caplog):
    caplog.set_level(logging.INFO, logger="relrag.application.index_timing")
    queued = datetime.now(UTC)
    conn = AsyncMock()
    conn.execute.return_value.fetchone.return_value = (200, queued + timedelta(milliseconds=85))

    pool = MagicMock()
    pool.connection.return_value.__aenter__.return_value = conn
    with indexing_operation("reindex_request", 7) as timing:
        assert await _wait_for_refresh(pool, 7, timing, queued) == 200
    (report,) = summaries(caplog)
    assert report["stages_ms"]["queue"]["sum"] == 85
