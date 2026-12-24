"""Negotiate the representation of native RelRAG responses before serialization."""

import falcon.asgi
import msgspec

MSGPACK = "application/msgpack"


class PassthroughResponse:
    """Keep standard vector stores, errors and file bytes on their original wire format."""

    async def process_response(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        resource: object,
        req_succeeded: bool,
    ) -> None:
        route = req.uri_template or ""
        if not (
            route.startswith("/v1/external/")
            or route == "/v1/collections/{collection_id}/search"
            or route == "/v1/collections/{collection_id}/external/knowledge-memberships"
        ):
            return

        # The gateway URL does not identify the delegated user or their current ACL.
        resp.set_header("Cache-Control", "private, no-store")
        if not req_succeeded or not 200 <= resp.status_code < 300 or resp.media is None:
            return

        resp.append_header("Vary", "Accept")
        if req.client_prefers(("application/json", MSGPACK)) == MSGPACK:
            resp.data = msgspec.msgpack.encode(resp.media)
            resp.content_type = MSGPACK
