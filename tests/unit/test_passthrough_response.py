"""Wire compatibility of RelRAG's native endpoints behind the gateway."""

import falcon.asgi
import msgspec
import pytest
from falcon import testing

from relrag.interfaces.api.middleware.passthrough import PassthroughResponse

PAYLOAD = {"passages": [{"text": "Сообщение\n一", "position": 0, "score": 0.123, "anchor": None}]}
CONTENT = "/v1/external/files/test/content"
BINARY = "application/msgpack"
PREFER = {"Accept": f"{BINARY}, application/json;q=0.5"}


class Resource:
    async def on_get(self, req, resp, **params):
        if req.get_param("view") == "denied":
            raise falcon.HTTPForbidden()
        if req.get_param("view") == "invalid":
            resp.status = falcon.HTTP_400
            resp.media = {"error": "Invalid filter"}
            return
        if req.get_param("view") == "offline":
            resp.status = falcon.HTTP_503
            resp.media = {"error": "embeddings_unavailable"}
            return
        if req.get_param("view") == "preview":
            resp.content_type = "application/octet-stream"
            resp.data = b"\xff\x01"
        elif req.get_param("view") == "missing":
            raise falcon.HTTPNotFound()
        else:
            resp.media = PAYLOAD

    async def on_post(self, req, resp, **params):
        resp.media = await req.get_media()


@pytest.fixture
def client():
    app = falcon.asgi.App(middleware=[PassthroughResponse()])
    for path in (
        CONTENT,
        "/v1/external/memories/search",
        "/v1/external/chat-files/{file_id}",
        "/v1/collections/{collection_id}/search",
        "/v1/collections/{collection_id}/external/knowledge-memberships",
        "/v1/vector_stores/{vector_store_id}/search",
        "/v1/collections/{collection_id}/permissions",
        "/health",
    ):
        app.add_route(path, Resource())
    return testing.TestClient(app)


@pytest.mark.parametrize(
    "accept",
    [
        "*/*",
        "application/*",
        "application/json",
        "application/msgpack;q=0",
        "application/json, application/msgpack;q=0.2",
    ],
)
def test_default_json(client, accept):
    result = client.simulate_get(CONTENT, headers={"Accept": accept})
    assert result.json == PAYLOAD
    assert result.headers["cache-control"] == "private, no-store"
    assert "Accept" in result.headers["vary"]


@pytest.mark.parametrize(
    "path",
    [
        CONTENT,
        "/v1/external/memories/search",
        "/v1/external/chat-files/id",
        "/v1/collections/id/search",
        "/v1/collections/id/external/knowledge-memberships",
    ],
)
def test_binary_response_to_json_request(client, path):
    result = client.simulate_post(path, headers=PREFER, json=PAYLOAD)
    assert result.status_code == 200
    assert result.content_type == BINARY
    assert msgspec.msgpack.decode(result.content) == PAYLOAD
    assert int(result.headers["content-length"]) == len(result.content)
    assert result.headers["cache-control"] == "private, no-store"
    assert "Accept" in result.headers["vary"]


def test_errors_and_binary_previews(client):
    preview = client.simulate_get(CONTENT + "?view=preview", headers=PREFER)
    assert preview.content == b"\xff\x01"
    assert preview.content_type == "application/octet-stream"
    assert preview.headers["cache-control"] == "private, no-store"
    missing = client.simulate_get(CONTENT + "?view=missing", headers=PREFER)
    assert missing.status_code == 404
    assert missing.json["error"] == {"code": "NOT_FOUND", "message": "Not Found"}
    assert missing.headers["cache-control"] == "private, no-store"


@pytest.mark.parametrize(
    "path", ["/v1/collections/id/permissions", "/health"]
)
def test_standard_routes_unchanged(client, path):
    result = client.simulate_get(path, headers=PREFER)
    assert result.json == PAYLOAD
    assert "cache-control" not in result.headers


def test_vector_store_is_private_even_with_binary_preference(client):
    response = client.simulate_get("/v1/vector_stores/id/search", headers=PREFER)
    assert response.json == PAYLOAD
    assert response.headers["cache-control"] == "private, no-store"


@pytest.mark.parametrize("view,code", [("denied", "PERMISSION_DENIED"), ("invalid", "VALIDATION_ERROR"), ("offline", "embeddings_unavailable")])
def test_native_api_error_contract(client, view, code):
    response = client.simulate_get(CONTENT + "?view=" + view, headers=PREFER)
    assert response.json["error"]["code"] == code
    assert response.json["error"]["message"]
    assert response.content_type.startswith("application/json")
    assert response.headers["cache-control"] == "private, no-store"


def test_vector_store_error_contract_remains_unchanged(client):
    response = client.simulate_get("/v1/vector_stores/id/search?view=invalid", headers=PREFER)
    assert response.json == {"error": "Invalid filter"}


def test_existing_api_error_keeps_details_and_code():
    from relrag.interfaces.api.errors import native_error

    body = {"error": {"code": "VALIDATION_ERROR", "message": "Invalid", "details": {"field": "format"}}}
    assert native_error(400, body) == body
    error = native_error(500, {"error": "internal database details"})["error"]
    assert isinstance(error, dict)
    assert error["message"] == "Internal Server Error"
