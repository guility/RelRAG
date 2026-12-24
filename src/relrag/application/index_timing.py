"""Per-operation timings. Never attach request data, URLs, identifiers from paths or errors."""

import asyncio
import json
import logging
from collections import defaultdict
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import ceil
from time import perf_counter
from uuid import UUID, uuid4

log = logging.getLogger(__name__)


def _stats(samples: list[float]) -> dict[str, int | float]:
    values = sorted(samples)
    n = len(values)
    return {
        "count": n,
        "sum": round(sum(values), 3),
        "p50": round(values[ceil(n * 0.50) - 1], 3),
        "p95": round(values[ceil(n * 0.95) - 1], 3),
        "max": round(values[-1], 3),
    }


@dataclass
class IndexTiming:
    operation_id: str
    attempt: int
    started: float = field(default_factory=lambda: perf_counter())
    status: int = 200
    job_id: int | None = None
    samples: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    response_bytes: int = 0
    http_retries: int = 0
    split_batches: int = 0
    chunks: int = 0
    reuse_ratio: float | None = None

    def elapsed(self, phase: str, start: float) -> None:
        self.samples[phase].append(1000 * (perf_counter() - start))

    def queue(self, queued: datetime, claimed: datetime) -> None:
        if claimed >= queued:  # A polling client can join an already claimed job.
            self.samples["queue"].append((claimed - queued).total_seconds() * 1000)

    def finish(self, outcome: str) -> None:
        elapsed = (perf_counter() - self.started) * 1000
        record = {
            "operation_id": self.operation_id,
            "job_id": self.job_id,
            "status": self.status if self.status != 200 else None,
            "attempt": self.attempt,
            "outcome": outcome,
            "wall_ms": round(elapsed, 3),
            "inbox_to_finish_ms": (
                round(elapsed + sum(self.samples["queue"]), 3)
                if self.operation_id.startswith("s3:") and "queue" in self.samples
                else None
            ),
            "stages_ms": {
                key: _stats(samples) for key, samples in list(self.samples.items()) if samples
            },
            "http_retries": self.http_retries,
            "split_batches": self.split_batches,
            "response_bytes": self.response_bytes,
            "chunks": self.chunks,
            "vector_reuse_ratio": self.reuse_ratio if outcome == "ok" else None,
        }
        log.info("index_timing %s", json.dumps(record, separators=(",", ":")))


# Child tasks and asyncio.to_thread inherit the same operation. No state on shared clients.
current: ContextVar[IndexTiming | None] = ContextVar("index_timing", default=None)


@contextmanager
def indexing_operation(
    kind: str,
    identity: int | UUID | None = None,
    *,
    attempt: int = 1,
    queued_at: datetime | None = None,
) -> Iterator[IndexTiming]:
    existing = current.get()
    if existing is not None:
        yield existing
        return
    timing = IndexTiming(f"{kind}:{identity if identity is not None else uuid4()}", attempt)
    if queued_at is not None:
        timing.queue(queued_at, datetime.now(UTC))
    token = current.set(timing)
    outcome = "failed"
    try:
        yield timing
        outcome = "ok" if timing.status == 200 else "failed"
    except asyncio.CancelledError:
        outcome = "cancelled"
        raise
    finally:
        current.reset(token)
        timing.finish(outcome)


@contextmanager
def measure(phase: str) -> Iterator[None]:
    timing = current.get()
    if timing is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        timing.elapsed(phase, start)


@asynccontextmanager
async def transaction_time(phase: str) -> AsyncIterator[None]:
    """Include acquisition and final transaction commit/rollback in database timing."""
    with measure(phase):
        yield
