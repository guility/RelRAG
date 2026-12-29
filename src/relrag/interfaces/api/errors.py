"""Structured errors for document ingestion and delegated reads."""

from collections.abc import MutableMapping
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


def forbidden() -> APIError:
    return APIError(falcon.HTTP_403, "PERMISSION_DENIED", "Permission denied")


def unavailable(message: str) -> APIError:
    return APIError(falcon.HTTP_503, "VISION_UNAVAILABLE", message)
