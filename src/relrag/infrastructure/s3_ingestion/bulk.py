"""Bounded microbatches for the configured bulk ingestion importer only."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from time import perf_counter

from relrag.application.ports.embedding_provider import EmbeddingProvider

Vectors = list[list[float]]
log = logging.getLogger(__name__)


class Cohort[T, V]:
    """One serial consumer, with ownership retained until commit or rollback."""

    def __init__(self, consume: Callable[[list[T]], Awaitable[list[V]]], size: int, delay: float):
        self.consume = consume
        self.size = size
        self.delay = delay
        self.pending: list[tuple[T, asyncio.Future[V]]] = []
        self.full = asyncio.Event()
        self.consumer: asyncio.Task[None] | None = None

    async def submit(self, item: T) -> V:
        future: asyncio.Future[V] = asyncio.get_running_loop().create_future()
        self.pending.append((item, future))
        if len(self.pending) >= self.size:
            self.full.set()
        if self.consumer is None or self.consumer.done():
            self.consumer = asyncio.create_task(self._run())
        # Lease validation inside the transaction is mandatory even if a
        # cancelled waiter leaves an already running operation behind.
        return await future

    async def _run(self) -> None:
        while self.pending:
            if len(self.pending) < self.size:
                try:
                    async with asyncio.timeout(self.delay):
                        await self.full.wait()
                except TimeoutError:
                    pass
            self.full.clear()
            group = [(x, f) for x, f in self.pending[: self.size] if not f.cancelled()]
            del self.pending[: self.size]
            if not group:
                continue
            await self._deliver(group)

    async def _deliver(self, group: list[tuple[T, asyncio.Future[V]]]) -> None:
        try:
            output = await self.consume([x for x, _ in group])
            if len(output) != len(group):
                raise ValueError("Incomplete bulk operation")
        except Exception as exc:
            for _, f in group:
                if not f.done():
                    f.set_exception(exc)
        else:
            for (_, f), value in zip(group, output, strict=True):
                if not f.done():
                    f.set_result(value)


async def embed_many(provider: EmbeddingProvider, batches: list[list[str]]) -> list[Vectors]:
    flat = [text for batch in batches for text in batch]
    started = perf_counter()
    vectors = await provider.embed(flat)
    if len(vectors) != len(flat):
        raise ValueError("Wrong number of bulk embeddings")
    log.info(
        "bulk_embed documents=%d vectors=%d ms=%.1f",
        len(batches),
        len(flat),
        (perf_counter() - started) * 1000,
    )
    result: list[Vectors] = []
    offset = 0
    for batch in batches:
        result.append(vectors[offset : offset + len(batch)])
        offset += len(batch)
    return result
