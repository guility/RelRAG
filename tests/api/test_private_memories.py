"""Private memory vectors use the signed Open WebUI subject on both API routes."""

import json
import secrets
from unittest.mock import AsyncMock, MagicMock

import pytest
from falcon.testing import TestClient

from relrag import main
from relrag.config import Settings
from relrag.infrastructure.auth.obo import issue_obo_assertion

MEMORIES = "/v1/external/memories"
SEARCH = MEMORIES + "/search"
ITEM = {"id": "one", "vector": [1, 0]}


@pytest.fixture
def api(monkeypatch):
    secret = secrets.token_urlsafe(32)
    pool = MagicMock(open=AsyncMock(), close=AsyncMock())
    conn = MagicMock(execute=AsyncMock())
    pool.connection.return_value.__aenter__.return_value = conn
    rows = conn.execute.return_value
    rows.fetchone.return_value = None
    rows.fetchall.return_value = []
    cursor = conn.cursor.return_value.__aenter__.return_value
    cursor.executemany = AsyncMock()
    settings = Settings(
        _env_file=None,
        relrag_obo_hmac_secret=secret,
        embedding_provider="hashing",
        keycloak_client_secret="",
        relrag_obo_issuers="relrag-obo/open-webui,relrag-obo/litellm",
    )
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "create_pool", lambda _: pool)

    def headers(owner="alice", actor="open-webui", issuer="relrag-obo/open-webui"):
        token = issue_obo_assertion(principal_id=owner, actor=actor, issuer=issuer, secret=secret)
        return {"Authorization": "Bearer relrag-obo-required", "X-RelRAG-OBO": token}

    return TestClient(main.create_relrag_app()), headers, conn, cursor


def test_only_openwebui_can_read_or_change_private_vectors(api):
    client, headers, conn, _ = api
    for auth, status in (
        ({}, 401),
        ({"Authorization": "Bearer relrag-obo-required"}, 401),
        (headers(owner="anonymous"), 401),
        (headers(actor="other"), 403),
        (headers(issuer="relrag-obo/litellm"), 403),
    ):
        assert (
            client.simulate_put(MEMORIES, headers=auth, json={"items": [ITEM]}).status_code
            == status
        )
        assert (
            client.simulate_post(SEARCH, headers=auth, json={"vector": [1]}).status_code == status
        )
    conn.execute.assert_not_awaited()


@pytest.mark.parametrize(
    "body",
    [
        {"owner_sub": "bob", "items": [ITEM]},
        {"items": [ITEM, ITEM]},
        {"items": [ITEM], "delete_ids": ["one"]},
        {"delete_ids": ["one", "one"]},
        {"items": [{"id": " ", "vector": [1]}]},
        {"items": [{**ITEM, "text": "must stay local"}]},
        {"items": [ITEM, {"id": "two", "vector": [1]}]},
        {"items": [{**ITEM, "vector": [0, 0]}], "replace_all": True},
        {"replace_all": True},
        {"replace_all": "yes", "items": []},
    ],
)
def test_reject_invalid_mutation_before_any_change(api, body):
    client, headers, conn, _ = api
    result = client.simulate_put(MEMORIES, headers=headers(), json=body)
    assert result.status_code == 400
    conn.execute.assert_not_awaited()


@pytest.mark.parametrize(
    "body",
    [
        {"vector": []},
        {"vector": [True]},
        {"vector": ["1"]},
        {"vector": [0]},
        {"vector": [1], "owner_sub": "bob"},
        {"vector": [1], "limit": 101},
    ],
)
def test_reject_invalid_query(api, body):
    client, headers, conn, _ = api
    assert client.simulate_post(SEARCH, headers=headers(), json=body).status_code == 400
    conn.execute.assert_not_awaited()


def test_update_only_affects_signed_owner(api):
    client, headers, conn, cursor = api
    result = client.simulate_put(
        MEMORIES, headers=headers(), json={"items": [ITEM], "delete_ids": ["two"]}
    )
    assert result.status_code == 200 and result.json == {"status": True}
    delete, params = conn.execute.await_args.args
    assert "DELETE FROM private_memory WHERE owner_sub" in delete
    assert params == ("alice", ["two"])
    sql, values = cursor.executemany.await_args.args
    assert "ON CONFLICT (owner_sub, memory_id)" in sql
    owner, memory_id, vector, space = values[0]
    assert space.startswith("legacy:")
    assert (owner, memory_id, json.loads(vector)) == ("alice", "one", [1, 0])


def test_reindex_and_clear_are_scoped_to_one_owner(api):
    client, headers, conn, cursor = api
    conn.execute.return_value.fetchone.return_value = (3,)
    result = client.simulate_put(MEMORIES, headers=headers(), json={"items": [ITEM]})
    assert result.status_code == 409 and result.json["error"]["code"] == "dimension_mismatch"
    cursor.executemany.assert_not_awaited()
    for items in ([ITEM], []):
        result = client.simulate_put(
            MEMORIES, headers=headers("bob"), json={"items": items, "replace_all": True}
        )
        assert result.status_code == 200
        sql, params = conn.execute.await_args.args
        assert "DELETE FROM private_memory WHERE owner_sub" in sql and params == ("bob",)
    cursor.executemany.assert_awaited_once()


def test_search_returns_only_ids_and_cosine_similarity(api):
    client, headers, conn, _ = api
    rows = conn.execute.return_value
    rows.fetchall.return_value = [("one", 1.0, True), ("two", -0.4, True)]
    result = client.simulate_post(
        SEARCH, headers=headers("bob"), json={"vector": [1, 0], "limit": 2}
    )
    assert result.status_code == 200
    assert result.json == {"data": [{"id": "one", "score": 1.0}, {"id": "two", "score": -0.4}]}
    sql, params = conn.execute.await_args.args
    assert "WHERE owner_sub" in sql and "<=>" in sql
    assert params[-2:] == ("bob", 2)
    rows.fetchall.return_value = [("one", None, True)]
    mismatch = client.simulate_post(SEARCH, headers=headers("bob"), json={"vector": [1]})
    assert mismatch.status_code == 409 and mismatch.json["error"]["code"] == "dimension_mismatch"


def test_same_dimension_stale_memory_rejects_partial_update_and_search(api):
    client, headers, conn, cursor = api
    # Only mismatching rows are returned by the owner-scoped compatibility check.
    conn.execute.return_value.fetchone.return_value = (2,)
    result = client.simulate_put(MEMORIES, headers=headers(), json={"items": [ITEM]})
    assert result.status_code == 409 and result.json["error"]["code"] == "embedding_space_mismatch"
    cursor.executemany.assert_not_awaited()
    conn.execute.return_value.fetchall.return_value = [("one", None, False)]
    result = client.simulate_post(SEARCH, headers=headers(), json={"vector": [1, 0]})
    assert result.status_code == 409 and "reindex" in result.json["error"]["message"].lower()
    assert "embedding_space" in conn.execute.await_args.args[0]
    result = client.simulate_put(
        MEMORIES, headers=headers("alice"), json={"items": [ITEM], "replace_all": True}
    )
    assert result.status_code == 200
    assert "embedding_space" in cursor.executemany.await_args.args[0]
