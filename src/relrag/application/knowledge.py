"""Stable wire identities and state transitions for independent knowledge bases."""

import hashlib
import json
from typing import Any
from uuid import UUID

Record = dict[str, Any]
ROLES = ("viewer", "editor", "admin")
BATCH = 32
PAGE = 100


class Rejected(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


def require(ok: object, message: str = "Invalid request") -> None:
    if not ok:
        raise Rejected(400, "VALIDATION_ERROR", message)


def conflict() -> Rejected:
    return Rejected(409, "VERSION_CONFLICT", "Version or command no longer matches")


def unavailable() -> Rejected:
    return Rejected(503, "TEMPORARILY_UNAVAILABLE", "Please retry later")


def missing() -> Rejected:
    return Rejected(404, "NOT_FOUND", "Resource unavailable")


def denied() -> Rejected:
    return Rejected(403, "PERMISSION_DENIED", "Permission denied")


def match(value: Any, revision: UUID) -> None:
    if value != etag(revision):
        raise Rejected(412, "PRECONDITION_FAILED", "Refresh the resource revision")


def identifier(value: Any) -> UUID:
    try:
        require(isinstance(value, str) and str(UUID(value)) == value, "Invalid identifier")
    except ValueError:
        require(False, "Invalid identifier")
    return UUID(value)


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def etag(value: Any) -> str:
    return f'"{value}"'


def base(row: Record, actor: str) -> Record:
    return {
        "knowledge_id": str(row["id"]),
        "collection_id": str(row["id"]),
        "name": row["name"],
        "retention_days": row["retention_days"],
        "effective_role": row["grants"][actor],
    }


def progress(row: Record) -> Record:
    state = row["state"]
    result: Record = {"state": state, "updated_at": row["updated_at"].isoformat()}
    if state in ("processing", "indexing", "awaiting_publication"):
        result.update(stage=state, attempt=row["attempt"])
        if row["next_attempt_at"]:
            result["next_attempt_at"] = row["next_attempt_at"].isoformat()
    if state == "failed" or "next_attempt_at" in result:
        result["error"] = {"code": "PROCESSING_FAILED", "message": "Processing failed"}
    return result


def receipt(row: Record) -> Record:
    state = row["state"]
    active = state not in ("superseded", "withdrawn", "receiving")
    result: Record = dict(
        knowledge_id=str(row["knowledge_id"]),
        operation_id=str(row["operation_id"]),
        kind=row["kind"],
        searchable=state == "published",
        original_available=active,
        **progress(row),
    )
    if row["canonical_id"] != row["operation_id"]:
        result["canonical_operation_id"] = str(row["canonical_id"])
    if active:
        result.update(
            file_id=str(row["file_id"]),
            version_id=str(row["version_id"]),
            sha256=row["sha256"],
            accepted_at=row["accepted_at"].isoformat(),
        )
    if state == "published":
        result.update(
            generation_id=str(row["generation_id"]), published_at=row["published_at"].isoformat()
        )
    return result


def membership(row: Record, actor: str, role: str) -> Record:
    result: Record = {
        "knowledge_id": str(row["knowledge_id"]),
        "file_id": str(row["file_id"]),
        "version_id": str(row["version_id"]),
        "filename": row["filename"],
        "etag": etag(row["etag"]),
        "state": row["binding"],
    }
    if row["binding"] == "retained":
        result.update(deletion_id=str(row["deletion_id"]), expires_at=row["expires_at"].isoformat())
    if row["binding"] == "attached":
        result.update(progress=progress(row), publication=None, source=None)
        if row["published_id"]:
            result["publication"] = {
                "version_id": str(row["published_version"]),
                "generation_id": str(row["generation"]),
            }
        if role != "viewer" and actor == row["actor"] and row["origin"] == row["knowledge_id"]:
            result["source"] = {
                "external_id": row["external_id"],
                "source_version": row["source_version"],
            }
    return result


def citation(kb: UUID, row: Record) -> Record:
    path = (
        f"/v1/knowledge-bases/{kb}/files/{row['file_id']}/versions/{row['version_id']}"
        f"/elements/{row['element_id']}"
    )
    return {
        "knowledge_id": str(kb),
        "file_id": str(row["file_id"]),
        "version_id": str(row["version_id"]),
        "element_id": str(row["element_id"]),
        "location": row["location"],
        "href": path,
    }
