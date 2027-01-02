"""Bounded write-behind for the dedicated bulk ingestion collection."""

import asyncio
import os
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from relrag.infrastructure.s3_ingestion.write_buffer import (
    BufferedProvider,
    DiskBuffer,
    PublicationWindow,
    scoped_upload,
)

VECTORS = [[0.25] * 1024]


def provider():
    upstream = AsyncMock()
    upstream.embed.return_value = VECTORS
    return BufferedProvider(upstream), upstream


@asynccontextmanager
async def upload(disk, reference="ref", knowledge="kb", name="NCT00000001.md"):
    async with scoped_upload(
        disk,
        domain="public",
        event_id=1,
        knowledge=knowledge,
        reference=reference,
        name=name,
        version="version",
        digest=b"digest",
        owner="subject",
    ) as scope:
        yield scope


def storage(root):
    return DiskBuffer(root, "kb", "space", 1024)


async def test_retry_after_failure_replays_exact_disk_payload_without_calling_model(tmp_path):
    wrapped, upstream = provider()
    with pytest.raises(RuntimeError, match="rollback"):
        async with upload(storage(tmp_path)):
            assert await wrapped.embed(["input"]) == VECTORS
            assert list(tmp_path.glob("*.bin"))
            raise RuntimeError("rollback")
    async with upload(storage(tmp_path)):
        assert await wrapped.embed(["input"]) == VECTORS
    assert upstream.embed.await_count == 1
    assert not list(tmp_path.glob("*.bin"))


async def test_double_buffer_overlaps_one_write_and_one_model_only(tmp_path):
    window = PublicationWindow()
    wrapped, upstream = provider()
    disk = storage(tmp_path)
    release = asyncio.Event()
    second = asyncio.Event()
    commits = []

    async def work(index):
        async with upload(disk, str(index)):
            if index == 2:
                second.set()
            await wrapped.embed([str(index)])
            assert not commits or commits[-1] == index - 1
            commits.append(index)
            if index == 1:
                await release.wait()

    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        await window.dispatch(group, "a", lambda: work(1))
        next_job = group.create_task(window.dispatch(group, "b", lambda: work(2)))
        await second.wait()
        while len(list(tmp_path.glob("*.bin"))) != 2:
            await asyncio.sleep(0.01)
        assert upstream.embed.await_count == 2 and commits == [1] and not next_job.done()
        release.set()
        await next_job
        await window.dispatch(group, "c", lambda: work(3))
    assert commits == [1, 2, 3]
    assert not list(tmp_path.glob("*.bin"))


@pytest.mark.parametrize("change", ["model", "input", "source", "corrupt"])
async def test_replay_is_bound_to_model_ordered_inputs_and_upload(tmp_path, change):
    wrapped, upstream = provider()
    with pytest.raises(RuntimeError):
        async with upload(storage(tmp_path)):
            await wrapped.embed(["input"])
            raise RuntimeError()
    if change == "corrupt":
        next(tmp_path.glob("*.bin")).write_bytes(b"malformed")
    disk = DiskBuffer(tmp_path, "kb", "other" if change == "model" else "space", 1024)
    async with upload(disk, str(uuid4()) if change == "source" else "ref"):
        await wrapped.embed(["new" if change == "input" else "input"])
    assert upstream.embed.await_count == 2


@pytest.mark.parametrize("knowledge,name", [("other", "NCT00000001.md"), ("kb", "notes.md")])
async def test_other_uploads_stay_out_of_disk_buffer(tmp_path, knowledge, name):
    wrapped, _ = provider()
    async with upload(storage(tmp_path), knowledge=knowledge, name=name) as active:
        assert active is None
        await wrapped.embed(["other document"])
        assert not list(tmp_path.iterdir())


async def test_cancelled_publication_is_recovered_only_on_matching_attempt(tmp_path):
    wrapped, upstream = provider()
    staged = asyncio.Event()

    async def blocked():
        async with upload(storage(tmp_path)):
            await wrapped.embed(["input"])
            staged.set()
            await asyncio.Event().wait()

    async with asyncio.timeout(3):
        job = asyncio.create_task(blocked())
        await staged.wait()
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        async with upload(storage(tmp_path)):
            assert await wrapped.embed(["input"]) == VECTORS
    assert upstream.embed.await_count == 1
    assert not list(tmp_path.iterdir())


async def test_buffer_limit_fails_before_publication_and_stale_parts_are_collected(
    tmp_path, monkeypatch
):
    wrapped, _ = provider()
    disk = storage(tmp_path)
    part = tmp_path / "interrupted.part"
    part.write_bytes(b"unfinished")
    os.utime(part, (0, 0))
    monkeypatch.setattr("relrag.infrastructure.s3_ingestion.write_buffer.MAX_BYTES", 64)
    with pytest.raises(BufferError):
        async with upload(disk):
            await wrapped.embed(["input"])
            pytest.fail("full buffer must not start a commit")
    assert not list(tmp_path.iterdir())


async def test_io_failure_does_not_release_unpersisted_batch(tmp_path, monkeypatch):
    wrapped, _ = provider()

    def fail(fd):
        raise OSError("full")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="full"):
        async with upload(storage(tmp_path)):
            await wrapped.embed(["input"])
    assert not list(tmp_path.iterdir())


async def test_same_object_waits_for_previous_commit(tmp_path):
    wrapped, _ = provider()
    window = PublicationWindow()
    release = asyncio.Event()
    entered = asyncio.Event()

    async def initial():
        async with upload(storage(tmp_path)):
            await wrapped.embed(["input"])
            await release.wait()

    async def duplicate():
        entered.set()

    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        await window.dispatch(group, "same", initial)
        group.create_task(window.dispatch(group, "same", duplicate))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not entered.is_set()
        release.set()
    assert entered.is_set()
