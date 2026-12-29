"""Auth middleware - extracts user from JWT or allows anonymous."""

from dataclasses import dataclass

import falcon.asgi

from relrag.application.dto.read_target import ReadTarget
from relrag.infrastructure.auth.keycloak_provider import KeycloakProvider
from relrag.infrastructure.auth.obo import (
    ChunkingTarget,
    InvalidOBOAssertion,
    ReindexTarget,
    RemovalTarget,
    verify_obo_assertion,
)
from relrag.interfaces.api.errors import forbidden


@dataclass
class RequestUser:
    """User from request context."""

    user_id: str
    email: str | None = None
    username: str | None = None
    actor: str | None = None
    issuer: str | None = None
    via_passthrough: bool = False
    reindex_target: ReindexTarget | None = None
    chunking_target: ChunkingTarget | None = None
    read_target: ReadTarget | None = None
    removal_target: RemovalTarget | None = None


class AuthMiddleware:
    """Middleware that validates JWT and sets req.context.user."""

    def __init__(
        self,
        keycloak_provider: KeycloakProvider | None = None,
        *,
        obo_secret: str = "",
        require_passthrough: bool = False,
        obo_audience: str = "relrag-search",
        obo_issuers: set[str] | None = None,
    ) -> None:
        self._keycloak = keycloak_provider
        self._obo_secret = obo_secret
        self._require_passthrough = require_passthrough
        self._obo_audience = obo_audience
        self._obo_issuers = obo_issuers

    async def process_request(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response
    ) -> None:
        """Authenticate a direct caller or the signed subject behind LiteLLM."""
        auth = req.get_header("Authorization")
        # The passthrough marker requires delegation even when the gateway
        # receives no user token. It must never grant anonymous public access.
        passthrough = auth == "Bearer relrag-obo-required"
        if self._require_passthrough and not passthrough:
            # Only health probes and the container's own database smoke check
            # can run outside LiteLLM on a shared application network.
            if req.method == "GET" and req.path in ("/v1/health", "/v1/health/ready"):
                return
            if not (req.method == "GET" and req.path == "/v1/configurations"
                    and req.remote_addr in {"127.0.0.1", "::1"}):
                raise falcon.HTTPUnauthorized()
        forwarded = req.get_header("X-RelRAG-OBO")
        if forwarded is not None and not passthrough:
            raise falcon.HTTPUnauthorized()
        if auth and auth.startswith("Bearer "):
            token = auth[7:]
            if passthrough:
                if not forwarded or "," in forwarded:
                    raise falcon.HTTPUnauthorized()
                token = forwarded
            if self._obo_secret:
                try:
                    identity = verify_obo_assertion(
                        token,
                        secret=self._obo_secret,
                        audience=self._obo_audience,
                        allowed_issuers=self._obo_issuers,
                    )
                    removal = identity.removal_target
                    if removal and (
                        req.method != ("POST" if removal.action == "restore" else "DELETE")
                        or req.path != f"/v1/external/files/{removal.file_id}" + (
                            "/restore" if removal.action == "restore" else ""
                        )
                        or req.get_param("mode") != removal.action
                        or req.get_param("collection_id") != removal.collection_id
                    ):
                        raise falcon.HTTPForbidden()
                    target = identity.reindex_target
                    if target and (
                        req.method != "POST"
                        or req.path != f"/v1/external/files/{target.file_id}/reindex"
                    ):
                        raise falcon.HTTPForbidden()
                    settings = identity.chunking_target
                    if settings and (
                        req.method != "POST"
                        or req.path != f"/v1/external/files/chunking/{settings.knowledge_id}"
                    ):
                        raise falcon.HTTPForbidden()
                    read = identity.read_target
                    if read:
                        if read.knowledge_id:
                            allowed = req.method == "POST" and req.path in {
                                f"/v1/collections/{read.collection_id}/search",
                                f"/v1/vector_stores/{read.collection_id}/search",
                            }
                        else:
                            allowed = (
                                req.method == "GET"
                                and req.path == f"/v1/external/files/{read.file_id}/content"
                                and req.get_param("collection_id") == read.collection_id
                            )
                        if not allowed:
                            raise forbidden()
                    req.context.user = RequestUser(
                        user_id=identity.principal_id,
                        username=identity.principal_id,
                        actor=identity.actor,
                        issuer=identity.issuer,
                        via_passthrough=passthrough,
                        reindex_target=target,
                        chunking_target=settings,
                        read_target=read,
                        removal_target=removal,
                    )
                    return
                except InvalidOBOAssertion:
                    pass
            if passthrough:
                raise falcon.HTTPUnauthorized()
            if self._keycloak:
                user = self._keycloak.decode_token(token)
                if user:
                    req.context.user = RequestUser(
                        user_id=user.user_id,
                        email=user.email,
                        username=user.username,
                    )
                    return
            req.context.user = None
        else:
            req.context.user = RequestUser(user_id="anonymous")
