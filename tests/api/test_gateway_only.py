"""A shared network must never expose the delegated index anonymously."""

import secrets
from unittest.mock import AsyncMock

import falcon.asgi
from falcon.testing import TestClient

from relrag.infrastructure.auth.obo import issue_obo_assertion, verify_obo_assertion
from relrag.interfaces.api.middleware.auth import AuthMiddleware


def test_only_gateway_requests_reach_the_application():
    secret = secrets.token_urlsafe(32)
    auth = AuthMiddleware(verify_obo_assertion, obo_secret=secret, require_passthrough=True)
    app = falcon.asgi.App(middleware=[auth])
    endpoint = AsyncMock()
    app.add_route("/data", endpoint)
    app.add_route("/v1/health/ready", endpoint)
    client = TestClient(app)
    token = issue_obo_assertion(
        principal_id="reader", actor="open-webui", issuer="relrag-obo/open-webui", secret=secret
    )
    marker = "Bearer relrag-obo-required"
    for bearer in ("", "Bearer " + token, marker, "Bearer invalid"):
        assert client.simulate_get("/data", headers={"Authorization": bearer}).status_code == 401
    assert client.simulate_get("/v1/health/ready").status_code == 200
    headers = {"Authorization": marker, "X-RelRAG-OBO": token}
    assert client.simulate_get("/data", headers=headers).status_code == 200
