"""Live contract regressions. See README for the separate fault-injection boundaries."""

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from .client import Actor, Base, Record, metadata, uid

MARKER = "ARCTICORBIT781"
ORIGINAL = f"Recording 01:23 {MARKER}. Пример.\r\n".encode()
DENIED = (403, 404)


async def capability(owner: Actor) -> Record:
    caps = await owner.get("capabilities")
    assert caps["contract"] == "RelRAG Compatible API" and caps["version"] == "0.2.0-draft"
    assert {"core", "vector_stores"} <= set(caps["profiles"]) and "txt" in caps["extensions"]
    assert caps["max_file_bytes"] >= len(ORIGINAL) and caps["max_batch_size"] >= 1
    return caps


async def access(owner: Actor, second: Actor) -> Base:
    """C01, C02, C11. Recreate a client view using IDs, never names."""
    name, key = "HTTP lifecycle " + uid(), uid()
    first = await owner.create(name)
    kb = await owner.create(name, key=key)
    assert first != kb
    assert await owner.create(name, key=key, expected=200) == kb
    await owner.request(
        "POST", "knowledge-bases", 409, headers={"Idempotency-Key": key}, json={"name": name + "!"}
    )
    catalogue = await owner.items("knowledge-bases")
    assert {x["knowledge_id"] for x in catalogue if x["name"] == name} == {kb.id, first.id}
    assert kb.id not in {x["knowledge_id"] for x in await second.items("knowledge-bases")}
    await second.request("GET", kb.path, DENIED)
    path = kb.path + "/permissions"
    await second.request("GET", path, DENIED)
    stale = await owner.grant(kb, (second, "editor"))
    assert (await second.get(kb.path))["effective_role"] == "editor"
    await second.request("GET", path, DENIED)
    only_admin = {"grants": {owner.subject: "admin"}}
    await owner.request("PUT", path, 412, headers={"If-Match": stale}, json=only_admin)
    fresh = await owner.request("GET", path)
    await owner.request(
        "PUT",
        path,
        400,
        headers={"If-Match": fresh.headers["etag"]},
        json={"grants": {owner.subject: "viewer"}},
    )
    await owner.grant(kb, (second, "viewer"))
    entry = next(x for x in await second.items("knowledge-bases") if x["knowledge_id"] == kb.id)
    assert entry["effective_role"] == "viewer" and "grants" not in entry
    await second.request("GET", path, DENIED)
    await second.request("GET", kb.path + "/files", DENIED, params={"state": "retained"})
    return kb


async def duplicate_subject(owner: Actor, kb: Base) -> None:
    """Run at the raw HTTP boundary, before any JSON-normalizing reverse proxy."""
    path = kb.path + "/permissions"
    etag = (await owner.request("GET", path)).headers["etag"]
    principal = json.dumps(owner.subject)
    body = '{"grants":{' + principal + ':"viewer",' + principal + ':"admin"}}'
    await owner.request(
        "PUT",
        path,
        400,
        content=body,
        headers={"If-Match": etag, "Content-Type": "application/json"},
    )


async def original(actor: Actor, kb: Base, op: Record) -> str:
    """C03. In particular, byte ranges may split UTF-8 characters."""
    path = kb.version(op) + "/original"
    response = await actor.request("GET", path)
    assert response.content == ORIGINAL
    assert response.headers["content-type"].split(";")[0] == "application/octet-stream"
    etag = response.headers["etag"]
    assert etag.startswith('"') and etag.endswith('"')
    for spec, start, stop in (
        ("0-0", 0, 1),
        ("7-", 7, len(ORIGINAL)),
        ("-5", len(ORIGINAL) - 5, len(ORIGINAL)),
    ):
        part = await actor.request("GET", path, 206, headers={"Range": f"bytes={spec}"})
        assert part.content == ORIGINAL[start:stop] and part.headers["etag"] == etag
        assert part.headers["content-range"] == f"bytes {start}-{stop - 1}/{len(ORIGINAL)}"
    await actor.request("GET", path, 416, headers={"Range": f"bytes={len(ORIGINAL)}-"})
    conditional = await actor.request("GET", path, 304, headers={"If-None-Match": etag})
    assert not conditional.content
    return etag


async def first_delivery(
    owner: Actor, second: Actor, kb: Base, maximum: int, *, pending: bool = False
) -> Record:
    """C03, C04, C06. Use pending=True only with a paused consumer."""
    meta = metadata(ORIGINAL)
    op = await owner.upload(kb, ORIGINAL, meta)
    await original(second, kb, op)
    if pending:
        assert (await owner.get(kb.operation(op)))["state"] == "accepted"
        assert not (await owner.search(kb, MARKER))["results"]
    repeat = await owner.upload(kb, ORIGINAL, meta, op_id=op["operation_id"], expected=200)
    alias = await owner.upload(kb, ORIGINAL, meta, expected=200)
    assert alias["canonical_operation_id"] == op["operation_id"]
    assert alias["version_id"] == op["version_id"] == repeat["version_id"]
    bad = b"X" + ORIGINAL[1:]
    await owner.upload(kb, bad, meta, op_id=op["operation_id"], expected=422)
    await owner.upload(kb, bad, metadata(bad, external_id=meta["external_id"]), expected=409)
    assert len(await owner.items(kb.path + "/files")) == 1
    path = kb.path + "/operations/statuses"
    ids = [alias["operation_id"], uid(), op["operation_id"]]
    items = []
    for offset in range(0, len(ids), maximum):
        result = await owner.request(
            "POST", path, json={"operation_ids": ids[offset : offset + maximum]}
        )
        items.extend(result.json()["items"])
    assert [item["operation_id"] for item in items] == ids
    assert items[0]["canonical_operation_id"] == ids[2]
    assert items[1]["error"]["code"] == "NOT_FOUND"
    assert items[2]["file_id"] == op["file_id"]
    hidden = await second.request("POST", path, json={"operation_ids": [op["operation_id"]]})
    assert hidden.json()["items"][0]["error"]["code"] == "NOT_FOUND"
    for invalid in ([], ["malformed"], [ids[0]] * 2, [uid() for _ in range(maximum + 1)]):
        await owner.request("POST", path, 400, json={"operation_ids": invalid})
    return op


async def citations(actor: Actor, kb: Base, op: Record) -> tuple[str, str]:
    """C07 and C12. Both envelopes refer to the same element with the same coordinates."""
    native = await actor.search(kb, MARKER, ef_search=250, limit=1)
    (hit,) = native["results"]
    citation = hit["citation"]
    assert native["generation_id"] and hit["pack_id"] and hit["chunk_id"]
    assert citation["location"] == hit["location"]
    assert citation["location"]["version"] == 1 and citation["location"]["block"] == 1
    assert MARKER in hit["content"] and hit["metadata"]["source_file_name"] == "sample.txt"
    assert citation["knowledge_id"] == hit["metadata"]["knowledge_id"] == kb.id
    assert citation["file_id"] == hit["metadata"]["external_ref_id"] == op["file_id"]
    assert citation["version_id"] == op["version_id"]
    expected_path = f"{kb.version(op)}/elements/{citation['element_id']}"
    assert citation["href"].endswith(f"/v1/{expected_path}")
    element = await actor.get(expected_path)
    assert element["citation"] == citation and MARKER in element["text"]
    assert element["bibliography"]["title"]
    for comparison in (True, False):
        page = await actor.search(
            kb,
            MARKER,
            vector=True,
            comparison=comparison,
            file_id=None if comparison else op["file_id"],
            max_num_results=1,
            ranking_options={"relrag": {"ef_search": 250}},
        )
        assert page["search_query"] == MARKER and page["generation_id"] == native["generation_id"]
        assert page["has_more"] is False and page["next_page"] is None
        (vector,) = page["data"]
        attrs = vector["attributes"]
        assert attrs["citation"] == citation and attrs["location"] == citation["location"]
        assert vector["file_id"] == attrs["document_id"] == hit["document_id"]
        assert attrs["external_ref_id"] == op["file_id"] and attrs["knowledge_id"] == kb.id
        assert attrs["chunk_id"] == hit["chunk_id"]
        assert vector["filename"] == attrs["source_file_name"] == "sample.txt"
        assert MARKER in vector["content"][0]["text"]
    return expected_path, native["generation_id"]


async def malformed(owner: Actor, kb: Base) -> None:
    invalid: list[tuple[bool, Record]] = [
        (False, {"ef_search": 250.0}),
        (False, {"fts_weight": True}),
        (False, {"vector_weight": -1}),
        (False, {"filters": {"unknown": {"eq": "x"}}}),
        (True, {"query": [MARKER, "another query"]}),
        (True, {"rewrite_query": True}),
        (True, {"candidate_limit": 100}),
        (True, {"ranking_options": {"relrag": {"ef_search": 250.0}}}),
        (True, {"ranking_options": {"relrag": {"fts_weight": 0.5}}}),
    ]
    for vector, fields in invalid:
        body = {**kb.query(MARKER), **fields}
        await owner.request("POST", kb.search(vector), 400, json=body)


async def revocation(owner: Actor, second: Actor, kb: Base, op: Record, element: str) -> None:
    """C02. Revalidate even if a proxy already saw a successful GET or a partial GET."""
    etag = await original(second, kb, op)
    await owner.grant(kb)
    assert (await owner.get(kb.path + "/permissions"))["grants"] == {owner.subject: "admin"}
    for headers in ({}, {"Range": "bytes=0-1"}, {"If-None-Match": etag}):
        response = await second.request(
            "GET", kb.version(op) + "/original", DENIED, headers=headers
        )
        assert MARKER not in response.text and "etag" not in response.headers
    await second.request("GET", element, DENIED)
    for vector in (False, True):
        denied = await second.search(kb, MARKER, vector=vector, expected=DENIED)
        assert MARKER not in str(denied)


async def replacement(owner: Actor, second: Actor, kb: Base, old: Record) -> Record:
    """C01, C05. Failed head is visible while the earlier publication still serves reads."""
    await owner.grant(kb, (second, "viewer"))
    first = await owner.get(kb.file(old))
    assert first["source"]["source_version"] == "1"
    assert (await second.get(kb.file(old)))["source"] is None
    external_id = first["source"]["external_id"]
    invalid = b"    \r\n"
    second_meta = metadata(invalid, external_id=external_id, version="2", previous=first)
    failed = await owner.upload(kb, invalid, second_meta)
    await owner.wait(kb, failed, state="failed")
    current = await second.get(kb.file(old))
    assert (
        current["version_id"] == failed["version_id"] and current["progress"]["state"] == "failed"
    )
    assert (
        current["progress"]["error"]["code"]
        and current["publication"]["version_id"] == old["version_id"]
    )
    assert "operation_id" not in current["progress"]
    assert (await second.search(kb, MARKER))["results"][0]["citation"]["version_id"] == old[
        "version_id"
    ]
    await owner.reindex(kb, first, expected=409)
    data = b"CURRENTORBIT825"
    stale = metadata(data, external_id=external_id, version="3", previous=first)
    await owner.upload(kb, data, stale, expected=409)
    third = metadata(data, external_id=external_id, version="3", previous=current)
    newest = await owner.upload(kb, data, third)
    await owner.wait(kb, newest)
    await second.request("GET", kb.version(old) + "/original", (403, 404, 409))
    assert newest["file_id"] == old["file_id"] and newest["version_id"] != old["version_id"]
    assert (await second.search(kb, data.decode()))["results"][0]["citation"][
        "version_id"
    ] == newest["version_id"]
    return newest


async def memberships(owner: Actor, second: Actor, kb: Base, op: Record) -> None:
    """C08, C09, C10. Same-name files, two parallel links and a final, restorable unlink."""
    member = await owner.get(kb.file(op))
    second_copy = b"CURRENTORBIT825 additional evidence"
    another = await owner.upload(kb, second_copy)
    await owner.wait(kb, another)
    assert another["file_id"] != op["file_id"]
    assert len(await owner.items(kb.path + "/files")) == 2
    copies = [await owner.create("Copy " + uid()) for _ in range(2)]

    async def attach(target: Base) -> Record:
        body = {"source_knowledge_id": kb.id, "version_id": op["version_id"]}
        result = await owner.request(
            "PUT", target.file(op), json=body, headers={"Idempotency-Key": uid()}
        )
        assert result.json()["state"] == "attached"
        await owner.request(
            "PUT",
            target.file(op),
            409,
            json=dict(body, version_id=another["version_id"]),
            headers={"Idempotency-Key": uid()},
        )
        await owner.grant(target, (second, "viewer"))
        observed = await second.get(target.file(op))
        assert observed["source"] is None and observed["version_id"] == op["version_id"]
        return observed

    left, right = await asyncio.gather(*map(attach, copies))
    assert (await owner.detach(kb, member))["state"] == "detached"
    await owner.request("GET", kb.file(op), DENIED)
    hits = (await owner.search(kb, "CURRENTORBIT825", limit=1))["results"]
    assert hits[0]["citation"]["file_id"] == another["file_id"]
    assert (await owner.detach(copies[0], left))["state"] == "detached"
    await second.request("GET", copies[0].version(op) + "/original", DENIED)
    target = copies[1]
    assert (
        await second.request("GET", target.version(op) + "/original")
    ).content == b"CURRENTORBIT825"
    settings = await owner.request("GET", target.path)
    await owner.request(
        "PATCH",
        target.path,
        json={"retention_days": 7},
        headers={"If-Match": settings.headers["etag"]},
    )
    key = uid()
    gone = await owner.detach(target, right, key=key)
    assert gone["state"] == "retained" and gone["deletion_id"]
    expires = datetime.fromisoformat(gone["expires_at"])
    assert abs(expires - datetime.now(UTC) - timedelta(days=7)) < timedelta(minutes=2)
    await second.request("GET", target.path + "/files", DENIED, params={"state": "retained"})
    await second.request("GET", target.version(op) + "/original", DENIED)
    await owner.grant(target, (second, "editor"))
    assert await second.items(target.path + "/files", state="retained") == [gone]
    restore = target.file(op) + "/restore"
    body = {"deletion_id": gone["deletion_id"]}
    current = (
        await second.request("POST", restore, json=body, headers={"Idempotency-Key": uid()})
    ).json()
    assert current["etag"] != right["etag"] and current["version_id"] == right["version_id"]
    assert (await owner.detach(target, right, key=key))["deletion_id"] == gone["deletion_id"]
    assert (await owner.get(target.file(op)))["etag"] == current["etag"]
    await second.detach(target, right, expected=412)
    again = await second.detach(target, current)
    assert again["deletion_id"] != gone["deletion_id"]
    await second.request("POST", restore, 409, json=body, headers={"Idempotency-Key": uid()})
    assert (await owner.request("GET", kb.version(another) + "/original")).content == second_copy


async def lifecycle(
    owner: Actor, second: Actor, *, raw: bool = False, report: Callable[[str], None] = print
) -> None:
    caps = await capability(owner)
    kb = await access(owner, second)
    if raw:
        await duplicate_subject(owner, kb)
    report("catalogue, policy concurrency, duplicate creation verified")
    op = await first_delivery(owner, second, kb, caps["max_batch_size"])
    report("exact, partial, conditional downloads and operation aliases verified")
    await owner.wait(kb, op)
    path, initial = await citations(second, kb, op)
    await malformed(owner, kb)
    member = await owner.get(kb.file(op))
    job = await owner.reindex(kb, member)
    await owner.reindex(kb, member, op_id=job["operation_id"], expected=200)
    await owner.wait(kb, job)
    same_path, updated = await citations(second, kb, job)
    assert initial != updated and path == same_path
    await revocation(owner, second, kb, op, path)
    report("publication, reindex, stable citations, search validation and revoked reads verified")
    newest = await replacement(owner, second, kb, job)
    report("failed replacement, stale precondition and successful next version verified")
    await memberships(owner, second, kb, newest)
    report("independent links, configurable retention, editor restore and stale deletion verified")
