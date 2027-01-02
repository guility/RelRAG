"""Run against a disposable development catalogue with its real indexing worker."""

import asyncio
import os
from typing import Any

import httpx
import psycopg
import pytest
from falcon.testing import ASGIConductor
from psycopg.conninfo import make_conninfo
from tests.compatible.client import Actor, metadata, uid
from tests.compatible.lifecycle import MARKER, ORIGINAL, lifecycle

from relrag.config import get_settings
from relrag.infrastructure.auth.obo import issue_obo_assertion
from relrag.main import create_relrag_app

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        os.getenv("RELRAG_TEST_DISPOSABLE") != "yes" or os.getenv("RELRAG_TEST_KNOWLEDGE") != "1",
        reason="Requires an isolated disposable knowledge stack including a running worker",
    ),
]


@pytest.fixture
async def users():
    settings = get_settings()
    assert settings.embedding_provider == "hashing" and not settings.vision_model
    app: Any = create_relrag_app()
    async with (
        ASGIConductor(app),
        httpx.AsyncClient(
            base_url="http://asgi.local/v1/", transport=httpx.ASGITransport(app=app)
        ) as client,
    ):

        def delegated() -> Actor:
            principal = "test-" + uid()

            def headers() -> dict[str, str]:
                assertion = issue_obo_assertion(
                    principal_id=principal,
                    actor="open-webui",
                    issuer="relrag-obo/open-webui",
                    secret=settings.relrag_obo_hmac_secret,
                )
                return {"Authorization": "Bearer relrag-obo-required", "X-RelRAG-OBO": assertion}

            return Actor(client, principal, headers)

        yield delegated(), delegated()


async def test_disabled_profile_and_missing_domain(monkeypatch):
    monkeypatch.delenv("RELRAG_COMPATIBLE_API", raising=False)
    app: Any = create_relrag_app()
    async with (
        ASGIConductor(app),
        httpx.AsyncClient(
            base_url="http://asgi.local/v1/", transport=httpx.ASGITransport(app=app)
        ) as client,
    ):
        assertion = issue_obo_assertion(
            principal_id="test-" + uid(),
            actor="open-webui",
            issuer="relrag-obo/open-webui",
            secret=get_settings().relrag_obo_hmac_secret,
        )
        response = await client.get(
            "capabilities",
            headers={"Authorization": "Bearer relrag-obo-required", "X-RelRAG-OBO": assertion},
        )
    assert response.status_code == 404
    monkeypatch.setenv("RELRAG_COMPATIBLE_API", "true")
    monkeypatch.setenv("RELRAG_COMPATIBLE_DOMAIN", "missing")
    with pytest.raises(RuntimeError, match="Missing storage domain"):
        create_relrag_app()


async def test_lifecycle(users):
    await lifecycle(*users, raw=True)


async def test_separator_blocks_do_not_poison_vector_ranking(users):
    owner, _ = users
    kb = await owner.create("Separators")
    op = await owner.upload(kb, b"first paragraph\n---\nARCTICORBIT781")
    await owner.wait(kb, op)
    nearest = await owner.search(
        kb, MARKER, ef_search=100, candidate_limit=1, retrieval_mode="vector"
    )
    assert nearest["results"][0]["location"]["block"] == 3
    for route in (False, True):
        page = await owner.search(kb, MARKER, vector=route)
        row = page["data" if route else "results"][0]
        assert row.get("attributes", row)["location"]["block"] == 3
        await owner.search(kb, "---", vector=route, expected=400)


async def test_bad_transfers_do_not_consume_command_key(users):
    owner, other = users
    kb = await owner.create("Invalid requests")
    for value in ("not-a-uuid", uid().upper()):
        await owner.request("GET", f"{kb.path}/operations/{value}", 400)
    await owner.request("GET", f"{kb.path}/operations/{uid()}", 404)
    await owner.request("GET", f"knowledge-bases/{uid()}", 404)
    await owner.request("GET", kb.path + "/files?state=deleted", 400)
    op_id = uid()
    target = kb.path + "/uploads/" + op_id
    await owner.request("PUT", target, 415, json={})
    await owner.request("PUT", target, 400, files={"file": ("name", b"raw")})
    await owner.request("PUT", target, 400, files={"metadata": ("m.json", b"[]")})
    await owner.request("PUT", target, 400, files={"metadata": ("m.json", b"{")})
    invalid: list[tuple[dict[str, Any], int]] = [
        ({"filename": "../invalid.txt"}, 400),
        ({"filename": "bad.unsupported"}, 415),
        ({"size_bytes": False}, 400),
        ({"size_bytes": 10**12}, 413),
        ({"membership_etag": "tag"}, 400),
        ({"previous_version_id": uid(), "membership_etag": '"unknown"'}, 409),
    ]
    for overrides, expected in invalid:
        await owner.upload(
            kb, ORIGINAL, {**metadata(ORIGINAL), **overrides}, op_id=op_id, expected=expected
        )
    ready = await owner.upload(kb, ORIGINAL, op_id=op_id)
    await owner.wait(kb, ready)
    await other.request("GET", kb.version(ready) + "/original", 403)
    for route in ("fts", "vector", "hybrid", "trigram"):
        page = await owner.search(kb, MARKER, retrieval_mode=route, fusion="weighted")
        assert page["results"][0]["metadata"]["external_ref_id"] == ready["file_id"]
        assert (await owner.search(kb, MARKER, file_id=uid(), retrieval_mode=route))[
            "results"
        ] == []
    await owner.request("GET", kb.version(ready) + "/elements/" + uid(), 409)
    member = await owner.get(kb.file(ready))
    await owner.reindex(kb, {**member, "file_id": uid()}, expected=404)
    await owner.reindex(kb, {**member, "version_id": uid()}, expected=409)
    await owner.reindex(kb, member, op_id=op_id, expected=409)
    await owner.request("GET", kb.version({**ready, "version_id": uid()}) + "/original", 404)
    await owner.detach(kb, member)
    await owner.request("GET", kb.file(ready), 404)
    await owner.request("GET", kb.version(ready) + "/elements/" + uid(), 404)
    await owner.detach(kb, member, expected=404)


async def test_subject_and_receipt_isolation(users):
    owner, other = users
    kb, target = await asyncio.gather(owner.create("Source"), owner.create("Target"))
    meta = metadata(ORIGINAL)
    op = await owner.upload(kb, ORIGINAL, meta)
    await owner.upload(target, ORIGINAL, meta, expected=409)
    await owner.upload(kb, ORIGINAL, metadata(ORIGINAL), op_id=op["operation_id"], expected=409)
    await owner.grant(kb, (other, "editor"))
    own = await other.upload(kb, ORIGINAL, meta, op_id=op["operation_id"])
    assert own["file_id"] != op["file_id"]
    assert (await other.get(kb.file(op)))["source"] is None
    await owner.wait(kb, op)
    await other.wait(kb, own)
    key = uid()
    headers = {"Idempotency-Key": key}
    data = {"source_knowledge_id": kb.id, "version_id": op["version_id"]}
    link = target.file(op)
    await owner.request("PUT", target.file({"file_id": uid()}), 404, json=data, headers=headers)
    attached = (await owner.request("PUT", link, json=data, headers=headers)).json()
    assert (await owner.request("PUT", link, json=data, headers=headers)).json()[
        "etag"
    ] == attached["etag"]
    await owner.detach(target, attached)
    await owner.request("PUT", link, 409, json=data, headers=headers)
    await owner.detach(kb, await owner.get(kb.file(op)))
    await owner.request("PUT", link, 404, json=data, headers={"Idempotency-Key": uid()})
    await owner.request("POST", kb.search(), 400, json={"query": MARKER})
    await owner.request("POST", kb.search(True), 400, json=kb.query(MARKER, bad_option="x"))
    for option in ("trigram_rerank_limit", "ef_search"):
        await owner.search(kb, MARKER, expected=400, **{option: 250.0})
    ranking = {"relrag": {"trigram_rerank_limit": 10, "ef_search": 40}}
    page = await owner.search(kb, MARKER, vector=True, ranking_options=ranking)
    assert page["data"][0]["attributes"]["external_ref_id"] == own["file_id"]


async def test_service_outage_is_retryable(users, monkeypatch):
    from relrag.infrastructure.knowledge.objects import Originals

    owner, _ = users
    kb = await owner.create("Unmounted store")
    op = await owner.upload(kb, ORIGINAL)
    await owner.wait(kb, op)

    async def unreachable(*args):
        raise TimeoutError("sensitive upstream message")

    monkeypatch.setattr(Originals, "open_range", unreachable)
    failed = await owner.request("GET", kb.version(op) + "/original", 503)
    assert failed.json()["error"]["code"] == "TEMPORARILY_UNAVAILABLE"
    assert "sensitive" not in failed.text
    monkeypatch.setattr(Originals, "put", unreachable)
    await owner.upload(kb, ORIGINAL, expected=503)
    assert (await owner.get(kb.operation(op)))["searchable"]


async def test_cursor_bound_to_actor_resource_and_state(users, monkeypatch):
    from relrag.infrastructure.knowledge import catalogue

    monkeypatch.setattr(catalogue, "PAGE", 1)
    a, b = users
    kb, other = await a.create("A"), await a.create("B")
    assert len(await a.items("knowledge-bases")) == 2
    cursor = (await a.get("knowledge-bases"))["next_cursor"]
    await b.request("GET", "knowledge-bases", 409, params={"cursor": cursor})
    await a.request("GET", kb.path + "/files", 409, params={"cursor": cursor})
    await a.upload(kb, b"one")
    await a.upload(kb, b"two")
    assert len(await a.items(kb.path + "/files")) == 2
    cursor = (await a.get(kb.path + "/files"))["next_cursor"]
    await a.request("GET", kb.path + "/files", 409, params={"state": "retained", "cursor": cursor})
    await a.request("GET", other.path + "/files", 409, params={"cursor": cursor})
    await a.request("GET", kb.path + "/files", 409, params={"cursor": "invalid"})


async def test_query_error_envelopes_match(users):
    actor, _ = users
    kb = await actor.create("Search")
    for vector in (True, False):
        result = await actor.search(kb, [MARKER], expected=400, vector=vector)
        assert result["error"]["code"] == "VALIDATION_ERROR"


async def test_reader_faults_never_return_a_partial_page(users, monkeypatch):
    """Mask the reader with per-test views while the real writer and worker stay available."""
    owner, _ = users
    kb = await owner.create("Reader faults")
    op = await owner.upload(kb, ORIGINAL)
    await owner.wait(kb, op)
    assert (await owner.search(kb, MARKER))["results"]
    namespace = "test_read_" + uid().replace("-", "")
    reader = os.environ["RELRAG_READER_DATABASE_URL"]
    async with await psycopg.AsyncConnection.connect(
        get_settings().database_url, autocommit=True
    ) as db:
        await db.execute(f"CREATE SCHEMA {namespace}")
        try:
            monkeypatch.setenv(
                "RELRAG_READER_DATABASE_URL",
                make_conninfo(reader, options=f"-csearch_path={namespace},public"),
            )
            for view, fields in (
                ("kb_base", "id, -1::bigint AS epoch"),
                ("kb_segments", "element_id, embedding, 'changed'::text AS embedding_space"),
                ("kb_segments", "element_id, embedding-embedding AS embedding, embedding_space"),
                ("kb_segments", "gen_random_uuid() AS element_id, embedding, embedding_space"),
            ):
                if view == "kb_segments":
                    fields += ", work_id, content, location, terms"
                await db.execute(
                    f"CREATE VIEW {namespace}.{view} AS SELECT {fields} FROM public.{view}"
                )
                # Observe the fault on B before asking the application to read through it.
                async with await psycopg.AsyncConnection.connect(
                    reader, autocommit=True
                ) as replica:
                    async with asyncio.timeout(5):
                        while True:
                            row = await (
                                await replica.execute(
                                    "SELECT to_regclass(%s)", (f"{namespace}.{view}",)
                                )
                            ).fetchone()
                            if row and row[0]:
                                break
                            await asyncio.sleep(0.01)
                app: Any = create_relrag_app()
                async with (
                    ASGIConductor(app),
                    httpx.AsyncClient(
                        base_url="http://asgi.local/v1/", transport=httpx.ASGITransport(app=app)
                    ) as client,
                ):
                    user = Actor(client, owner.subject, owner.headers)
                    failure = await user.search(kb, MARKER, expected=503)
                    assert failure["error"]["code"] == "TEMPORARILY_UNAVAILABLE"
                    assert MARKER not in str(failure)
                await db.execute(f"DROP VIEW {namespace}.{view}")
        finally:
            await db.execute(f"DROP SCHEMA {namespace} CASCADE")
    assert (await owner.search(kb, MARKER))["results"]


async def test_limits_reserve_capacity_for_another_publisher(users, monkeypatch):
    from relrag.infrastructure.knowledge.objects import Originals

    owner, other = users
    a, b = await owner.create("Bulk import"), await other.create("Single file")
    entered, release = asyncio.Event(), asyncio.Event()
    put = Originals.put

    async def waiting(objects, key, stream, size, checksum):
        entered.set()
        await release.wait()
        await put(objects, key, stream, size, checksum)

    monkeypatch.setattr(Originals, "put", waiting)
    monkeypatch.setenv("RELRAG_KB_PUBLISHER_TRANSFERS", "1")
    monkeypatch.setenv("RELRAG_KB_TRANSFERS", "2")
    app: Any = create_relrag_app()
    async with (
        ASGIConductor(app),
        httpx.AsyncClient(
            base_url="http://asgi.local/v1/", transport=httpx.ASGITransport(app=app)
        ) as client,
        asyncio.timeout(15),
    ):
        a1, b1 = [Actor(client, user.subject, user.headers) for user in users]
        async with asyncio.TaskGroup() as group:
            group.create_task(a1.upload(a, ORIGINAL))
            try:
                await entered.wait()
                await a1.upload(a, b"second", expected=429)
                entered.clear()
                group.create_task(b1.upload(b, b"own capacity"))
                await entered.wait()
                await a1.upload(a, b"third", expected=429)
                assert (await a1.get(a.path))["effective_role"] == "admin"
            finally:
                release.set()
    monkeypatch.setenv("RELRAG_KB_QUEUE_BYTES", "1")
    await other.upload(b, b"over byte budget", expected=429)


async def test_authority_does_not_expand_on_profile_change(users, monkeypatch):
    from relrag.application.dto.read_target import ReadTarget

    owner, _ = users
    kb = await owner.create("Legacy")
    assertion = issue_obo_assertion(
        principal_id=owner.subject,
        actor="open-webui",
        issuer="relrag-obo/open-webui",
        secret=get_settings().relrag_obo_hmac_secret,
        read_target=ReadTarget(kb.collection, kb.id),
    )
    await owner.request(
        "POST", kb.search(), 403, json=kb.query(MARKER), headers={"X-RelRAG-OBO": assertion}
    )
    await owner.request(
        "POST", "collections/" + uid() + "/search", (403, 404), json={"query": MARKER}
    )
    monkeypatch.setenv("RELRAG_SYNC_STANDBY_NAME", "unconfirmed_peer")
    await owner.request("GET", kb.path, 503)
    monkeypatch.setenv("RELRAG_REQUIRE_PASSTHROUGH", "false")
    get_settings.cache_clear()
    try:
        app: Any = create_relrag_app()
        async with (
            ASGIConductor(app),
            httpx.AsyncClient(
                base_url="http://asgi.local/v1/", transport=httpx.ASGITransport(app=app)
            ) as client,
        ):
            assert (await client.get("capabilities")).status_code == 401
    finally:
        get_settings.cache_clear()
