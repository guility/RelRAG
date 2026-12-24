"""OpenAI-compatible embedding provider."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from time import perf_counter

import httpx
from openai import APIConnectionError, APIStatusError, AsyncOpenAI, DefaultAsyncHttpxClient

from relrag.application.index_timing import current, measure
from relrag.application.ports.embedding_provider import EmbeddingCheckpoint

# SDK retries share a task, concurrent batches do not. Do not inspect URLs or bodies.
_body_end: ContextVar[float | None] = ContextVar("embedding_body_end", default=None)


async def _request_sent(request: httpx.Request) -> None:
    timing = current.get()
    if timing is not None:
        request.extensions["relrag_start"] = perf_counter()
        if request.headers.get("x-stainless-retry-count", "0") != "0":
            timing.http_retries += 1


async def _headers_received(response: httpx.Response) -> None:
    timing = current.get()
    start = response.request.extensions.get("relrag_start")
    if timing is None or start is None:
        return
    timing.elapsed("http_headers", start)
    # HTTPX caches aread(). Read here to time it while retaining normal SDK retries,
    # parsing, error mapping and base64 handling. No second read from the network.
    with measure("http_body"):
        body = await response.aread()
        timing.response_bytes += len(body)
    _body_end.set(perf_counter())



class EmbeddingsUnavailable(RuntimeError):
    """Temporary provider failure, distinct from a successful empty search."""


class OpenAIEmbeddingProvider:
    """Embedding provider using OpenAI-compatible API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        *,
        batch_size: int | None = None,
        concurrency: int | None = None,
        litellm_bypass_cache: bool | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("Embedding request timeout must be positive")
        if max_retries < 0:
            raise ValueError("Embedding request retries cannot be negative")
        giga = model == "giga-embeddings"
        self._batch_size = (8 if giga else 32) if batch_size is None else batch_size
        self._concurrency = (6 if giga else 3) if concurrency is None else concurrency
        if self._batch_size <= 0 or self._concurrency <= 0:
            raise ValueError("Embedding batch size and concurrency must be positive")
        self._slots = asyncio.Semaphore(self._concurrency)
        self._bypass_cache = giga if litellm_bypass_cache is None else litellm_bypass_cache
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=max_retries,
            http_client=DefaultAsyncHttpxClient(
                timeout=timeout_seconds,
                event_hooks={"request": [_request_sent], "response": [_headers_received]},
            ),
        )
        self._model = model

    @asynccontextmanager
    async def _slot(self) -> AsyncIterator[None]:
        with measure("slot"):
            await self._slots.acquire()
        try:
            yield
        finally:
            self._slots.release()

    async def embed(
        self, texts: list[str], *, checkpoint: EmbeddingCheckpoint | None = None
    ) -> list[list[float]]:
        """Generate embeddings for texts."""
        if not texts:
            return []
        size = self._batch_size
        if len(texts) <= size:
            async with self._slot():
                return await self._batch(texts)

        if checkpoint is not None and not await checkpoint.prepare():
            checkpoint = None
        offsets = range(0, len(texts), size)
        pending = iter(offsets)
        vectors: list[list[float]] = [[]] * len(texts)

        async def consume() -> None:
            for offset in pending:
                batch = texts[offset : offset + size]
                result = checkpoint.restore(offset, batch) if checkpoint else None
                if result is None:
                    async with self._slot():
                        result = await self._batch(batch)
                    if checkpoint:
                        await checkpoint.confirm(offset, batch, result)
                vectors[offset : offset + size] = result

        tasks = [asyncio.create_task(consume()) for _ in range(min(len(offsets), self._concurrency))]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return vectors

    async def _batch(self, batch: list[str]) -> list[list[float]]:
        started = perf_counter()
        token = _body_end.set(None)
        try:
            if self._bypass_cache:
                # Partial LiteLLM cache hits can reset indices for the uncached subset.
                response = await self._client.embeddings.create(
                    model=self._model,
                    input=batch,
                    extra_body={"cache": {"no-cache": True, "no-store": True}},
                )
            else:
                response = await self._client.embeddings.create(model=self._model, input=batch)
        except (APIConnectionError, APIStatusError, TimeoutError) as exc:
            if isinstance(exc, APIStatusError) and exc.status_code < 500 and exc.status_code not in (408, 429):
                raise
            raise EmbeddingsUnavailable("Embedding service temporarily unavailable") from exc
        finally:
            timing = current.get()
            body_end = _body_end.get()
            _body_end.reset(token)
            if timing is not None:
                timing.elapsed("request", started)
        if timing is not None and body_end is not None:
            timing.elapsed("sdk_decode", body_end)
        ordered = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in ordered] == list(range(len(batch))):
            return [item.embedding for item in ordered]
        if len(batch) == 1 or len(ordered) != len(batch):
            raise EmbeddingsUnavailable("Invalid embedding indices")
        if timing is not None:
            timing.split_batches += 1
        half = len(batch) // 2
        return await self._batch(batch[:half]) + await self._batch(batch[half:])
