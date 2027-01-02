"""Overlap the next clinical upload with the previous index transaction.

The S3 inbox owns retries, leases and source data. Only validated float32 vectors
are spooled. A file cannot become ready before the regular transaction commits.
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import struct
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from relrag.application.index_timing import measure
from relrag.application.ports.embedding_provider import EmbeddingCheckpoint, EmbeddingProvider
from relrag.application.use_cases.embedding_validation import validate_embedding_batch
from relrag.config import get_settings
from relrag.infrastructure.s3_ingestion.bulk import Cohort, Vectors, embed_many

log = logging.getLogger(__name__)
MAX_BYTES = 64 * 1024 * 1024
TTL = 3600


def _digest(values: object) -> bytes:
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).digest()


class DiskBuffer:
    """One bounded, private volume for one configured Open WebUI knowledge base."""

    def __init__(self, root: Path, knowledge: str, space: str, dimensions: int) -> None:
        self.root = root
        self.knowledge = knowledge
        self.space = space
        self.dimensions = dimensions
        self._row = struct.Struct(f"!{dimensions}f")

    def sweep(self) -> int:
        used = 0
        cutoff = time.time() - TTL
        for path in self.root.iterdir():
            if path.suffix not in (".bin", ".part"):
                continue
            try:
                info = path.stat()
                if info.st_mtime < cutoff:
                    path.unlink(missing_ok=True)
                else:
                    used += info.st_size
            except FileNotFoundError:
                continue  # A committing sibling just released its slot.
        return used

    def read(self, key: bytes, count: int) -> list[list[float]] | None:
        path = self.root / (key.hex() + ".bin")
        try:
            info = path.stat()
            if info.st_size != count * self._row.size + 32 or info.st_mtime < time.time() - TTL:
                return None
            data = path.read_bytes()
        except FileNotFoundError:
            return None
        body = data[32:]
        if hashlib.sha256(key + body).digest() != data[:32]:
            return None
        vectors = [list(row) for row in self._row.iter_unpack(body)]
        validate_embedding_batch(vectors, expected_count=count, expected_dimensions=self.dimensions)
        return vectors

    def write(self, key: bytes, vectors: list[list[float]]) -> Path:
        size = self._row.size * len(vectors) + 32
        if self.sweep() + size > MAX_BYTES:
            raise BufferError("Embedding write buffer is full")
        body = b"".join(self._row.pack(*vector) for vector in vectors)
        target = self.root / (key.hex() + ".bin")
        fd, name = tempfile.mkstemp(dir=self.root, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(hashlib.sha256(key + body).digest())
                out.write(body)
                out.flush()
                os.fsync(out.fileno())
            os.replace(name, target)
            self.sync()
        finally:
            Path(name).unlink(missing_ok=True)
        return target

    def sync(self) -> None:
        descriptor = os.open(self.root, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def acknowledge(self, path: Path) -> None:
        path.unlink(missing_ok=True)
        self.sync()


@dataclass
class _Slot:
    released: asyncio.Event
    previous: asyncio.Task[None] | None

    async def wait_for_writer(self) -> None:
        if self.previous is not None:
            await asyncio.shield(self.previous)


@dataclass
class _Upload:
    disk: DiskBuffer
    identity: bytes
    path: Path | None = None
    bulk: bool = False


_slot: ContextVar[_Slot | None] = ContextVar("write_slot", default=None)
_current: ContextVar[_Upload | None] = ContextVar("buffered_upload", default=None)


class PublicationWindow:
    """Single producer and FIFO writer. Each task retains its own renewable event claim."""

    def __init__(self) -> None:
        self.last: asyncio.Task[None] | None = None
        self.key: str | None = None

    async def dispatch(
        self, group: asyncio.TaskGroup, key: str, work: Callable[[], Coroutine[Any, Any, Any]]
    ) -> None:
        previous = self.last
        slot = _Slot(asyncio.Event(), previous)
        same_key = key == self.key

        async def run() -> None:
            token = _slot.set(slot)
            try:
                if same_key:
                    await slot.wait_for_writer()
                await work()
            finally:
                _slot.reset(token)
                slot.released.set()

        self.last = group.create_task(run())
        self.key = key
        # Release only after fsync, or at the very end for unbuffered work.
        await slot.released.wait()
        await slot.wait_for_writer()
        slot.previous = None


def _eligible(
    domain: str,
    knowledge: object,
    target: str,
    reference: str | None,
    name: str,
    event_id: int | None,
    owner: object,
) -> bool:
    return bool(
        domain == "public"
        and knowledge == target
        and reference
        and event_id
        and isinstance(owner, str)
        and owner.strip()
        and re.fullmatch(r"NCT[0-9]{8}\.md", name)
    )


@asynccontextmanager
async def scoped_upload(
    disk: DiskBuffer | None,
    *,
    domain: str,
    event_id: int | None,
    knowledge: object,
    reference: str | None,
    name: str,
    version: str,
    digest: bytes,
    owner: object,
    bulk: bool = False,
) -> AsyncIterator[str | None]:
    if disk is None or not _eligible(
        domain, knowledge, disk.knowledge, reference, name, event_id, owner
    ):
        if slot := _slot.get():
            await slot.wait_for_writer()
        yield None
        return
    upload = _Upload(
        disk,
        _digest(
            (
                1,
                domain,
                event_id,
                knowledge,
                reference,
                name,
                version,
                digest.hex(),
                owner,
                disk.space,
                disk.dimensions,
            )
        ),
    )
    upload.bulk = bulk
    token = _current.set(upload)
    try:
        yield disk.knowledge
        if upload.path is not None:
            try:
                await asyncio.to_thread(disk.acknowledge, upload.path)
            except OSError:
                # Already committed. The TTL will collect a stale file.
                log.warning("Could not release a committed vector buffer entry")
    finally:
        _current.reset(token)


class BufferedProvider:
    def __init__(self, inner: EmbeddingProvider) -> None:
        self.inner = inner
        self.batch: Cohort[list[str], Vectors] = Cohort(partial(embed_many, inner), 4, 0.035)
        self.io = asyncio.Lock()

    async def embed(
        self, texts: list[str], *, checkpoint: EmbeddingCheckpoint | None = None
    ) -> list[list[float]]:
        upload = _current.get()
        if upload is None:
            return await self.inner.embed(texts, checkpoint=checkpoint)
        disk = upload.disk
        key = _digest((upload.identity.hex(), texts))
        vectors = await asyncio.to_thread(disk.read, key, len(texts))
        if vectors is None:
            if upload.bulk and not get_settings().embedding_model_revision:
                vectors = await self.batch.submit(texts)
            else:
                vectors = await self.inner.embed(texts, checkpoint=checkpoint)
            validate_embedding_batch(
                vectors, expected_count=len(texts), expected_dimensions=disk.dimensions
            )
            with measure("buffer_sync"):
                async with self.io:
                    upload.path = await asyncio.to_thread(disk.write, key, vectors)
            log.info("bulk ingestion vectors persisted count=%d", len(texts))
        else:
            upload.path = disk.root / (key.hex() + ".bin")
            log.info("bulk ingestion vectors restored count=%d", len(texts))
        if slot := _slot.get():
            slot.released.set()
            with measure("write_wait"):
                await slot.wait_for_writer()
        return vectors
