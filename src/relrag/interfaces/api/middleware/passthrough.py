"""Negotiate the representation of native RelRAG responses before serialization."""

import json

import falcon.asgi
import msgspec

from relrag.interfaces.api.errors import native_error

MSGPACK = "application/msgpack"


class PassthroughResponse:
    """Keep vector stores and file bytes on their original wire format."""

    async def process_response(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        resource: object,
        req_succeeded: bool,
    ) -> None:
        route = req.uri_template or req.path
        vector = route.startswith("/v1/vector_stores/")
        if (vector or route.startswith(("/v1/knowledge-bases", "/v1/external/"))
                or route in ("/v1/capabilities", "/v1/collections/{collection_id}/search",
                             "/v1/collections/{collection_id}/external/knowledge-memberships")):
            # The gateway URL does not identify the subject or current ACL.
            resp.set_header("Cache-Control", "private, no-store")
            if resp.status_code in (429, 503) and not resp.get_header("Retry-After"):
                resp.set_header("Retry-After", "2")
        if resp.status_code >= 400 and route.startswith("/v1/") and (
            not vector or getattr(req.context, "knowledge_profile", False)
        ):
            payload = resp.media
            if payload is None and resp.data:
                try:
                    payload = json.loads(resp.data)
                except (ValueError, UnicodeError):
                    payload = None
            resp.data = None
            resp.text = None
            resp.content_type = "application/json"
            resp.media = native_error(resp.status_code, payload)
        if not (
            route.startswith("/v1/external/")
            or route == "/v1/collections/{collection_id}/search"
            or route == "/v1/collections/{collection_id}/external/knowledge-memberships"
        ):
            return

        if not req_succeeded or not 200 <= resp.status_code < 300 or resp.media is None:
            return

        resp.append_header("Vary", "Accept")
        if req.client_prefers(("application/json", MSGPACK)) == MSGPACK:
            resp.data = msgspec.msgpack.encode(resp.media)
            resp.content_type = MSGPACK
