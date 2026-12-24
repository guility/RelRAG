"""Auth middleware - extracts user from JWT or allows anonymous."""

from dataclasses import dataclass

import falcon.asgi

from relrag.infrastructure.auth.keycloak_provider import KeycloakProvider
from relrag.infrastructure.auth.obo import InvalidOBOAssertion, ReindexTarget, verify_obo_assertion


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


class AuthMiddleware:
    """Middleware that validates JWT and sets req.context.user."""

    def __init__(
        self,
        keycloak_provider: KeycloakProvider | None = None,
        *,
        obo_secret: str = "",
        obo_audience: str = "relrag-search",
        obo_issuers: set[str] | None = None,
    ) -> None:
        self._keycloak = keycloak_provider
        self._obo_secret = obo_secret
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
                    target = identity.reindex_target
                    if target and (
                        req.method != "POST"
                        or req.path != f"/v1/external/files/{target.file_id}/reindex"
                    ):
                        raise falcon.HTTPForbidden()
                    req.context.user = RequestUser(
                        user_id=identity.principal_id,
                        username=identity.principal_id,
                        actor=identity.actor,
                        issuer=identity.issuer,
                        via_passthrough=passthrough,
                        reindex_target=target,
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
