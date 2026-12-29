"""Structured errors for document ingestion and delegated reads."""

from collections.abc import MutableMapping
from http import HTTPStatus
from typing import Any

import falcon


class APIError(falcon.HTTPError):
    def __init__(self, status: str, code: str, message: str) -> None:
        super().__init__(status, description=message)
        self.payload = {"error": {"code": code, "message": message}}

    def to_dict(
        self, obj_type: type[MutableMapping[str, Any]] = dict
    ) -> MutableMapping[str, Any]:
        data = obj_type()
        data.update(self.payload)
        return data


_STATUS_CODES = {
    400: "VALIDATION_ERROR", 401: "UNAUTHORIZED", 403: "PERMISSION_DENIED",
    404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED", 409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE", 422: "VALIDATION_ERROR", 429: "RATE_LIMITED",
    500: "INTERNAL_ERROR", 503: "SERVICE_UNAVAILABLE", 504: "GATEWAY_TIMEOUT",
}


def native_error(status: int, payload: object) -> dict[str, object]:
    """Serialize legacy responses, APIError and framework errors in the native format."""
    data = payload if isinstance(payload, dict) else {}
    error = data.get("error")
    if isinstance(error, dict) and error.get("code") and error.get("message"):
        return data
    code = _STATUS_CODES.get(status, f"HTTP_{status}")
    message = HTTPStatus(status).phrase if status in HTTPStatus._value2member_map_ else "Request failed"
    if isinstance(error, str) and error:
        if error.isidentifier() and "_" in error:
            code = error
            message = data.get("detail") or error.replace("_", " ").capitalize()
        elif status < 500:
            message = error
    elif status < 500 and data.get("description"):
        message = data["description"]
    return {"error": {"code": code, "message": message}}


def forbidden() -> APIError:
    return APIError(falcon.HTTP_403, "PERMISSION_DENIED", "Permission denied")


def unavailable(message: str) -> APIError:
    return APIError(falcon.HTTP_503, "VISION_UNAVAILABLE", message)
