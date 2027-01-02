"""Bounded concurrent synthetic uploads, reindex, receipt polling and exact-marker reads."""

import asyncio
import math
import time
from collections import defaultdict

from .client import Actor, Base, Record, uid
from .lifecycle import DENIED, MARKER, ORIGINAL, capability


def summary(samples: list[float]) -> Record:
    ordered = sorted(samples)
    assert ordered

    def percentile(p: float) -> float:
        return round(ordered[math.ceil(p * len(ordered)) - 1] * 1000, 2)

    return {
        "n": len(samples),
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "max_ms": percentile(1),
    }


async def load(owner: Actor, other: Actor, *, files: int = 16, reads: int = 30) -> Record:
    """Return a report only if all searches, citations and published receipts agree."""
    assert 2 <= files <= 100 and 4 <= reads <= 1000
    caps = await capability(owner)
    count = caps["max_batch_size"]
    large = min(16384, caps["max_file_bytes"])
    assert large >= 512
    main = await owner.create("Concurrent search " + uid())
    extra = await owner.create("Independent stream " + uid())
    control = await owner.upload(main, ORIGINAL)
    await owner.wait(main, control)
    member = await owner.get(main.file(control))
    version = control["version_id"]
    metrics: defaultdict[str, list[float]] = defaultdict(list)
    generations = set()
    received: dict[str, tuple[Base, Record, float, str]] = {}
    published: dict[str, Record] = {}
    sizes = (256, large)
    payload = b"Independent test record. No personal information. "
    wall = time.monotonic

    async def read(phase: str | None, vector: bool) -> Record:
        started = wall()
        page = await owner.search(
            main, MARKER, vector=vector, **({"max_num_results": 1} if vector else {"limit": 1})
        )
        elapsed = wall() - started
        (hit,) = page["data" if vector else "results"]
        citation: Record = (hit["attributes"] if vector else hit)["citation"]
        assert citation["file_id"] == control["file_id"] and citation["knowledge_id"] == main.id
        assert citation["version_id"] == version and MARKER in str(hit["content"])
        if phase:
            generations.add(page["generation_id"])
            metrics[phase + ("_vector_store" if vector else "_native")].append(elapsed)
        return citation

    citation = await read(None, False)
    assert await read(None, True) == citation
    for vector in (False, True):
        await other.search(main, MARKER, vector=vector, expected=DENIED)

    async def readers(phase: str, vector: bool, until: asyncio.Event | None = None) -> None:
        loops = 0
        # Concurrent samples must start while a writer or an accepted job is
        # still active. Keep the same request cadence in all three phases.
        while not until.is_set() if until else loops < reads:
            assert await read(phase, vector) == citation
            loops += 1
        assert loops

    async def producer(kb: Base, stream: int) -> None:
        for i in range(files):
            size = sizes[i % len(sizes)]
            marker = f"SOURCE{stream}ENTRY{i:04d}"
            data = (marker.encode() + b" " + payload * (size // len(payload) + 1))[:size]
            started = wall()
            op = await owner.upload(kb, data)
            accepted = wall()
            metrics[f"upload_{size}_bytes"].append(accepted - started)
            received[op["operation_id"]] = (kb, op, accepted, marker)
            if i < 2:
                response = await owner.request("GET", kb.version(op) + "/original")
                assert response.content == data
                metrics[f"download_{size}_bytes"].append(wall() - accepted)

    async def poll() -> None:
        while not finished.is_set() or len(published) < len(received):
            for kb in (main, extra):
                ids = [
                    key for key, row in received.items() if row[0] == kb and key not in published
                ]
                for i in range(0, len(ids), count):
                    batch = ids[i : i + count]
                    start = wall()
                    response = await owner.request(
                        "POST", kb.path + "/operations/statuses", json={"operation_ids": batch}
                    )
                    metrics["batch"].append(wall() - start)
                    items = response.json()["items"]
                    assert [op["operation_id"] for op in items] == batch
                    for op in items:
                        op_id = op["operation_id"]
                        assert op["state"] in (
                            "accepted",
                            "processing",
                            "indexing",
                            "awaiting_publication",
                            "published",
                        )
                        assert op["searchable"] == (op["state"] == "published")
                        assert op["version_id"] == received[op_id][1]["version_id"]
                        if op["searchable"]:
                            published[op_id] = op
                            metrics["accept_to_observed_publication"].append(
                                wall() - received[op_id][2]
                            )
            await asyncio.sleep(0.1)

    async def writers() -> None:
        start = wall()
        async with asyncio.TaskGroup() as group:
            group.create_task(producer(main, 1))
            group.create_task(producer(extra, 2))
            reindex = group.create_task(owner.reindex(main, member))
        metrics["ingest_wall"].append(wall() - start)
        finished.set()
        await owner.wait(main, reindex.result())
        await exhausted.wait()
        done.set()

    async def poll_to_completion() -> None:
        await poll()
        exhausted.set()

    async with asyncio.timeout(240):
        async with asyncio.TaskGroup() as group:
            for vector in (False, True):
                group.create_task(readers("baseline", vector))

        finished, exhausted, done = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async with asyncio.TaskGroup() as group:
            group.create_task(writers())
            group.create_task(poll_to_completion())
            for vector in (False, True):
                group.create_task(readers("concurrent", vector, done))

        assert len(received) == len(published) == files * 2
        assert len(generations) > 1
        async with asyncio.TaskGroup() as group:
            for vector in (False, True):
                group.create_task(readers("after", vector))
        for key, (kb, op, _, marker) in received.items():
            assert op["file_id"] == published[key]["file_id"]
            page = await owner.search(kb, marker, limit=1)
            (hit,) = page["results"]
            assert hit["citation"]["file_id"] == op["file_id"]
            assert hit["citation"]["version_id"] == op["version_id"] and marker in hit["content"]
        for vector in (False, True):
            assert await read(None, vector) == citation
            await other.search(main, MARKER, vector=vector, expected=DENIED)
        original = await owner.get(main.version(control) + "/elements/" + citation["element_id"])
        assert original["citation"] == citation and MARKER in original["text"]

    total = sum(sizes[i % 2] for i in range(files)) * 2
    duration = metrics.pop("ingest_wall")[0]
    return {
        "accepted": len(received),
        "published": len(published),
        "verified_markers": len(published),
        "observed_generations": len(generations),
        "ingest_bytes": total,
        "ingest_wall_s": round(duration, 3),
        "ingest_mib_s": round(total / 2**20 / duration, 3),
        "timings": {key: summary(values) for key, values in sorted(metrics.items())},
    }
