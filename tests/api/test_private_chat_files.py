"""Private attachments never participate in collection or bulk document search."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock
from uuid import uuid4

import falcon.asgi
import pytest
from falcon.testing import TestClient as Client

from relrag.infrastructure.chunking.recursive_chunker import RecursiveChunker
from relrag.infrastructure.document_parsers import registry
from relrag.infrastructure.persistence.postgres.chat_files import PostgresChatFiles
from relrag.interfaces.api.middleware.auth import RequestUser
from relrag.interfaces.api.resources.private_chat_files import PrivateChatFiles


class Actor:
    async def process_request(self, req, resp):
        req.context.user = RequestUser(
            user_id="alice", actor="open-webui", issuer="relrag-obo/open-webui"
        )


@pytest.fixture
def api():
    conn = AsyncMock()

    @asynccontextmanager
    async def connection():
        yield conn

    pool = AsyncMock()
    pool.connection = connection
    embeddings = AsyncMock()
    embeddings.embed.return_value = [[1.0] * 1024]
    app = falcon.asgi.App(middleware=[Actor()])
    resource = PrivateChatFiles(
        PostgresChatFiles(pool), embeddings, RecursiveChunker(), 1024, lambda *args: registry.parse_file(*args), query_prefix="Instruct: Найди ответ\nQuery: "
    )
    app.add_route("/files/{file_id:uuid}", resource)
    app.add_route("/files/{file_id:uuid}/search", resource, suffix="search")
    return Client(app), conn, embeddings, "/files/" + str(uuid4())


@pytest.mark.parametrize("payload", [{}, {"filename": "a.txt", "content_base64": "!"}])
def test_reject_bad_file_before_writing(api, payload):
    client, conn, embeddings, url = api
    assert client.simulate_put(url, json=payload).status_code == 400
    conn.execute.assert_not_called()
    embeddings.embed.assert_not_called()


def test_missing_or_other_owners_attachment_does_not_call_embeddings(api):
    client, conn, embeddings, url = api
    conn.execute.return_value.fetchone.return_value = None
    assert client.simulate_get(url).status_code == 404
    assert (
        client.simulate_post(url + "/search", json={"query": "abc", "limit": 3}).status_code == 404
    )
    assert client.simulate_delete(url).status_code == 200
    embeddings.embed.assert_not_called()
    for call in conn.execute.await_args_list:
        assert "alice" in call.args[1] and "owner_sub" in call.args[0]


def test_search_returns_anchored_passage_only_from_one_file(api):
    client, conn, embeddings, url = api
    conn.execute.return_value.fetchone.return_value = ("ready", None)
    loc = {"type": "pdf_page", "page": 3, "version": 1}
    conn.execute.return_value.fetchall.return_value = [(1, "Chapter", loc, 0.93, 0.1)]
    result = client.simulate_post(url + "/search", json={"query": "Chapter", "limit": 3})
    assert result.status_code == 200
    (hit,) = result.json["data"]
    assert hit["location"] == loc and hit["content"] == "Chapter"
    assert hit["chunk_id"] and hit["score"] == 0.93
    embeddings.embed.assert_awaited_once_with(["Instruct: Найди ответ\nQuery: Chapter"])
    assert conn.execute.await_args.args[1][-3:] == ("english", "english", "chapter")
    for call in conn.execute.await_args_list:
        assert "alice" in call.args[1] and url.split("/")[-1] in map(str, call.args[1])


def test_search_reranks_before_clipping_and_keeps_each_anchor(api):
    client, conn, _, url = api
    conn.execute.return_value.fetchone.return_value = ("ready", None)
    # A compound question retrieves the title and the last line before the first point.
    conn.execute.return_value.fetchall.return_value = [
        (2, "Код вечерней смены", {"page": 3}, 0.93, 0.3),
        (0, "График наблюдений", {"page": 1}, 0.82, 0.2),
        (3, "Завершение смены", {"page": 4}, 0.75, 0.1),
        (1, "Первый пункт — подготовка", {"page": 2}, 0.72, 0.2),
    ]
    response = client.simulate_post(
        url + "/search",
        json={"query": "Первый пункт графика наблюдений и код вечерней смены", "limit": 3},
    )
    assert response.status_code == 200
    assert [hit["location"]["page"] for hit in response.json["data"]] == [3, 1, 2]
    sql, args = conn.execute.await_args_list[-1].args
    assert "owner_sub=%s AND file_id=%s" in sql and "ts_rank_cd" in sql
    assert "russian" in args and any("пункт" in str(value) for value in args)


def test_no_unsigned_access():
    app = falcon.asgi.App()
    app.add_route("/files/{file_id:uuid}", PrivateChatFiles(None, None, None, 1024, registry.parse_file))
    assert Client(app).simulate_get("/files/" + str(uuid4())).status_code in (401, 403)


def test_stale_chat_embedding_is_rejected_before_and_after_embedding(api):
    client, conn, embeddings, url = api
    conn.execute.return_value.fetchone.side_effect = [
        ("ready", "previous"), ("ready", None), ("ready", "previous"),
    ]
    for count in (0, 1):
        result = client.simulate_post(url + "/search", json={"query": "Chapter"})
        assert result.status_code == 409 and "reindex" in result.json["description"].lower()
        assert embeddings.embed.await_count == count
    assert "FOR SHARE" in conn.execute.await_args.args[0]


def test_chat_retry_replaces_only_stale_revision_of_same_attachment(api):
    import base64
    from unittest.mock import MagicMock

    client, conn, embeddings, url = api
    body = {"filename": "check.txt", "content_base64": base64.b64encode(b"Original").decode()}
    conn.execute.return_value.fetchone.return_value = ("ready", None)
    assert client.simulate_put(url, json=body).status_code == 200
    embeddings.embed.assert_not_awaited()
    conn.execute.reset_mock()
    conn.execute.return_value.fetchone.return_value = ("ready", "stale")
    conn.execute.return_value.rowcount = 1
    conn.transaction = MagicMock()
    conn.cursor = MagicMock()
    insert = AsyncMock()
    conn.cursor.return_value.__aenter__.return_value.executemany = insert
    assert client.simulate_put(url, json=body).status_code == 200
    embeddings.embed.assert_awaited_once_with(["Original"])
    _, update, delete = conn.execute.await_args_list
    assert "embedding_space IS NOT DISTINCT FROM" in update.args[0]
    assert update.args[1][-2:] == ("stale", "ready")
    assert "DELETE FROM private_chat_chunk" in delete.args[0]
    assert tuple(map(str, delete.args[1])) == ("alice", url.split("/")[-1])
    insert.assert_awaited_once()


def test_retry_updates_old_private_index_after_enabling_vision(api, monkeypatch):
    import base64
    from unittest.mock import MagicMock

    from relrag.infrastructure.document_parsers import ParseResult

    client, conn, embeddings, url = api
    body = {"filename": "slides.md", "content_base64": base64.b64encode(b"Original").decode()}
    parsed = ParseResult("Slide 123", {})
    parsed.image_source_hash = b"x" * 32
    monkeypatch.setattr(
        "relrag.infrastructure.document_parsers.registry.parse_file", lambda *_: parsed
    )
    conn.execute.return_value.fetchone.return_value = ("ready", None, b"old extraction")
    conn.execute.return_value.rowcount = 1
    conn.transaction = MagicMock()
    conn.cursor = MagicMock()
    conn.cursor.return_value.__aenter__.return_value.executemany = AsyncMock()
    assert client.simulate_put(url, json=body).status_code == 200
    embeddings.embed.assert_awaited_once_with(["Slide 123"])


ATTACHMENT = {"filename": "a.txt", "content_base64": "aGVsbG8="}


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"filename": " ", "content_base64": "AA=="}, 400),
        ({"filename": "a.txt", "content_base64": "A" * 8200}, 413),
        (ATTACHMENT, 413),
    ],
)
def test_limits_name_encoded_and_decoded_length(api, monkeypatch, payload, expected):
    client, conn, embeddings, url = api
    monkeypatch.setattr("relrag.interfaces.api.resources.private_chat_files.MAX_BYTES", 1)
    assert client.simulate_put(url, json=payload).status_code == expected
    conn.execute.assert_not_called()
    embeddings.embed.assert_not_awaited()


@pytest.mark.parametrize("vision", [True, False])
def test_parse_errors_never_publish_or_leak_details(api, monkeypatch, vision):
    from relrag.application.dto.parsed_document import ParseResult
    from relrag.domain.exceptions import VisionUnavailable

    def parse(*args):
        if vision:
            raise VisionUnavailable("Vision not available")
        return ParseResult("", {})

    client, conn, embeddings, url = api
    monkeypatch.setattr(registry, "parse_file", parse)
    result = client.simulate_put(url, json=ATTACHMENT)
    assert result.status_code == (503 if vision else 422)
    if vision:
        assert result.json["error"]["code"] == "VISION_UNAVAILABLE"
    conn.execute.assert_not_called()
    embeddings.embed.assert_not_awaited()


def test_conflicting_digest_keeps_existing_index(api):
    client, conn, embeddings, url = api
    conn.execute.return_value.fetchone.return_value = None
    assert client.simulate_put(url, json=ATTACHMENT).status_code == 409
    embeddings.embed.assert_not_awaited()
    assert conn.execute.await_count == 1


@pytest.mark.parametrize("invalid_vector", [True, False])
def test_failed_embedding_or_concurrent_publication_cannot_overwrite_ready_file(
    api, invalid_vector
):
    client, conn, embeddings, url = api
    conn.execute.return_value.fetchone.return_value = ("pending", None, None)
    conn.execute.return_value.rowcount = 0
    if invalid_vector:
        embeddings.embed.return_value = [[]]
    result = client.simulate_put(url, json=ATTACHMENT)
    assert result.status_code == (500 if invalid_vector else 409)
    query, args = conn.execute.await_args.args
    assert "SET state='failed'" in query and "AND state='pending'" in query
    assert tuple(map(str, args[:2])) == ("alice", url.split("/")[-1])
    assert not conn.cursor.called


def test_views_verify_owner_and_clip_only_the_matching_excerpt(api):
    client, conn, _, url = api
    row = conn.execute.return_value
    row.fetchone.return_value = ("ready", "text", b"preview", True)
    assert client.simulate_get(url, params={"view": "bad"}).status_code == 400
    conn.execute.assert_not_called()
    assert client.simulate_get(url).json == {"content": "text"}
    assert client.simulate_get(url, params={"view": "status"}).json == {
        "status": "ready",
        "has_text": True,
        "has_preview": True,
    }
    preview = client.simulate_get(url, params={"view": "preview"})
    assert preview.content == b"preview" and preview.content_type == "application/octet-stream"
    loc = {"type": "pdf_page", "page": 3, "version": 1}
    row.fetchall.return_value = [(1, "text", loc)]
    response = client.simulate_get(url, params={"view": "passages", "start": 1, "end": 3})
    assert response.json == {
        "passages": [{"chunk_id": "1", "location": loc, "start": 0, "end": 4, "content": "ex"}]
    }
    for call in conn.execute.await_args_list:
        assert "owner_sub" in call.args[0] and "alice" in call.args[1]
    row.fetchone.return_value = ("pending", "text", None, False)
    assert client.simulate_get(url, params={"view": "preview"}).status_code == 404
    assert client.simulate_get(url, params={"view": "passages"}).status_code == 409


@pytest.mark.parametrize(
    "payload", [{"query": "q", "owner": "bob"}, {"query": " "}, {"query": "q", "limit": True}]
)
def test_bad_query_rejected_before_owner_lookup(api, payload):
    client, conn, embeddings, url = api
    assert client.simulate_post(url + "/search", json=payload).status_code == 400
    conn.execute.assert_not_called()
    embeddings.embed.assert_not_awaited()


@pytest.mark.parametrize(("rows", "status"), [([], 404), ([(1, "q", None, None, 0.0)], 409)])
def test_empty_or_outdated_private_index_never_yields_a_hit(api, rows, status):
    client, conn, _, url = api
    conn.execute.return_value.fetchone.return_value = ("ready", None)
    conn.execute.return_value.fetchall.return_value = rows
    response = client.simulate_post(url + "/search", json={"query": "q"})
    assert response.status_code == status
    assert "data" not in response.json
