"""Authorization, source identity and error handling on the upload routes."""

import base64
import hashlib
import io

import httpx
import pytest
from PIL import Image

from relrag.config import get_settings


@pytest.fixture
def collection(client):
    config = client.simulate_post(
        "/v1/configurations", json={"embedding_model": "test", "chunk_size": 512}
    )
    return client.simulate_post(
        "/v1/collections", json={"configuration_id": config.json["id"]}
    ).json["id"]


@pytest.fixture
def gateway(monkeypatch):
    calls = []
    monkeypatch.setenv("VISION_MODEL", "test-vision")
    monkeypatch.setenv("VISION_API_BASE", "https://test.invalid/v1")
    monkeypatch.setenv("VISION_API_KEY", "test-only")
    get_settings.cache_clear()

    def respond(self, request):
        calls.append(request.url.host)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Слайд 123"}}]})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    yield calls
    get_settings.cache_clear()


def transcript(color="blue"):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, "PNG")
    return (
        f"00:12\n![Экран](data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()})\n00:23"
    )


def upload(client, collection, content, path="/v1/documents"):
    req = httpx.Request(
        "POST",
        "https://test.invalid",
        data={"collection_id": collection},
        files={"files": ("slides.md", content.encode(), "text/markdown")},
    )
    return client.simulate_post(
        path, headers={"Content-Type": req.headers["Content-Type"]}, body=req.read()
    )


def test_file_hash_uses_source_even_when_captions_match(client, collection, gateway):
    docs = []
    for color in ["blue", "red", "blue"]:
        source = transcript(color)
        doc = upload(client, collection, source).json["documents"][0]
        assert doc["source_hash"] == hashlib.sha256(source.encode()).hexdigest()
        assert "Слайд 123" in doc["content"] and "base64" not in doc["content"]
        docs.append(doc["id"])
    assert docs[0] == docs[2] != docs[1]


def test_changed_model_refreshes_same_bytes_and_keeps_public_digest(
    client, collection, gateway, monkeypatch
):
    source = transcript()
    before = upload(client, collection, source).json["documents"][0]
    monkeypatch.setenv("VISION_MODEL", "replacement")
    get_settings.cache_clear()
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request",
        lambda *_: httpx.Response(200, json={"choices": [{"message": {"content": "Новый 456"}}]}),
    )
    after = upload(client, collection, source).json["documents"][0]
    assert "Новый 456" in after["content"]
    assert after["id"] != before["id"]
    assert upload(client, collection, source).json["documents"][0]["id"] == after["id"]
    result = client.simulate_get(f"/v1/documents/{after['id']}?collection_id={collection}").json
    assert result["source_hash"] == after["source_hash"] == before["source_hash"]
    assert "Новый 456" in result["content"]


def test_json_content_with_markdown(client, collection, gateway):
    response = client.simulate_post(
        "/v1/documents", json={"collection_id": collection, "content": transcript()}
    )
    assert response.status_code == 201
    assert "Слайд 123" in response.json["content"] and "base64" not in response.json["content"]


@pytest.mark.parametrize("route", ["/v1/documents", "/v1/documents/stream"])
def test_denied_upload_never_leaves_relrag(
    client, collection, gateway, mock_permission_checker, route
):
    mock_permission_checker.check.return_value = False
    response = upload(client, collection, transcript(), route)
    assert not gateway
    assert response.status_code == 403 or b"Permission denied" in response.content


def test_no_partial_document_when_vision_fails(client, collection, gateway, monkeypatch):
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda *_: httpx.Response(503, text="sensitive")
    )
    result = upload(client, collection, transcript()).json
    assert not result["documents"] and "503" in result["errors"][0]["error"]
    assert "sensitive" not in str(result)
    response = client.simulate_post(
        "/v1/documents", json={"collection_id": collection, "content": transcript()}
    )
    assert response.status_code == 503
    assert response.json["error"]["code"] == "VISION_UNAVAILABLE"
    assert "503" in response.json["error"]["message"]
