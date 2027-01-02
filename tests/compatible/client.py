"""Only the HTTP boundary. No database, worker, object store or framework imports."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import httpx

Record = dict[str, Any]
Expected = int | tuple[int, ...]


def result(response: httpx.Response) -> Record:
    data = response.json()
    assert isinstance(data, dict)
    return data


def uid() -> str:
    return str(uuid4())


def metadata(
    data: bytes,
    *,
    external_id: str | None = None,
    version: str = "1",
    previous: Record | None = None,
) -> Record:
    result = {
        "external_id": external_id or uid(),
        "source_version": version,
        "filename": "sample.txt",
        "media_type": "text/plain",
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    if previous:
        result.update(previous_version_id=previous["version_id"], membership_etag=previous["etag"])
    return result


@dataclass(frozen=True)
class Base:
    id: str
    collection: str

    @property
    def path(self) -> str:
        return f"knowledge-bases/{self.id}"

    def file(self, op: Record) -> str:
        return f"{self.path}/files/{op['file_id']}"

    def version(self, op: Record) -> str:
        return f"{self.file(op)}/versions/{op['version_id']}"

    def operation(self, op: Record) -> str:
        return f"{self.path}/operations/{op['operation_id']}"

    def search(self, vector: bool = False) -> str:
        return ("vector_stores" if vector else "collections") + f"/{self.collection}/search"

    def query(
        self,
        text: str,
        *,
        vector: bool = False,
        file_id: str | None = None,
        comparison: bool = False,
        **fields: Any,
    ) -> Record:
        filters: Record = {"knowledge_id": {"eq": self.id}}
        if file_id:
            filters["external_ref_id"] = {"eq": file_id}
        if comparison:
            assert vector and not file_id
            filters = {"type": "eq", "key": "knowledge_id", "value": self.id}
        return dict(query=text, filters=filters, **fields)


class Actor:
    """A fresh credential can be issued per request, also for long load runs."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        subject: str,
        headers: Callable[[], dict[str, str]],
        *,
        prefix: str = "",
    ) -> None:
        self.http = http
        self.subject = subject
        self.headers = headers
        self.prefix = prefix

    async def request(
        self,
        method: str,
        path: str,
        expected: Expected = 200,
        *,
        headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        wire = dict(self.headers())
        for name, value in (headers or {}).items():
            wire[self.prefix + name] = value
        response = await self.http.request(method, path, headers=wire, **kwargs)
        allowed = (expected,) if isinstance(expected, int) else expected
        status = response.status_code
        if status not in allowed:
            # Never dump the credential, payload or proxy diagnostics.
            raise AssertionError(f"{method} {path}: expected {allowed}, got {status}")
        directives = {
            v.strip().lower() for v in response.headers.get("Cache-Control", "").split(",")
        }
        assert {"private", "no-store"} <= directives, f"{method} {path}: missing cache policy"
        if status in (429, 503):
            assert response.headers["Retry-After"].isdigit()
        return response

    async def get(self, path: str, **kwargs: Any) -> Record:
        return result(await self.request("GET", path, **kwargs))

    async def items(self, path: str, **params: str) -> list[Record]:
        seen = set()
        found = []
        while True:
            page = await self.get(path, params=params)
            found.extend(page["items"])
            cursor = page["next_cursor"]
            if cursor is None:
                return found
            assert cursor and cursor not in seen
            seen.add(cursor)
            params["cursor"] = cursor

    async def create(self, name: str, *, key: str | None = None, expected: Expected = 201) -> Base:
        response = await self.request(
            "POST",
            "knowledge-bases",
            expected,
            headers={"Idempotency-Key": key or uid()},
            json={"name": name},
        )
        item = response.json()
        assert item["effective_role"] == "admin" and item["name"] == name
        assert item["retention_days"] == 45
        return Base(item["knowledge_id"], item["collection_id"])

    async def grant(self, kb: Base, *roles: tuple[Actor, str]) -> str:
        path = kb.path + "/permissions"
        current = await self.request("GET", path)
        etag = current.headers["etag"]
        assert etag.startswith('"') and etag.endswith('"')
        grants = {self.subject: "admin", **{actor.subject: role for actor, role in roles}}
        result = await self.request(
            "PUT",
            path,
            headers={"If-Match": etag},
            json={"grants": grants},
        )
        assert result.json()["grants"] == grants
        return etag

    async def upload(
        self,
        kb: Base,
        content: bytes,
        meta: Record | None = None,
        *,
        op_id: str | None = None,
        expected: Expected = 202,
    ) -> Record:
        op_id = op_id or uid()
        meta = meta or metadata(content)
        parts = [
            # Some gateways rebuild unnamed fields as text/plain.
            ("metadata", ("metadata.json", json.dumps(meta), "application/json")),
            ("file", (meta["filename"], content, "application/octet-stream")),
        ]
        response = await self.request(
            "PUT",
            f"{kb.path}/uploads/{op_id}",
            expected,
            files=parts,
        )
        op = result(response)
        if response.status_code == 202:
            assert response.headers["Location"].endswith(f"/{kb.path}/operations/{op_id}")
            assert op["state"] == "accepted" and op["original_available"] and not op["searchable"]
            assert op["file_id"] and op["version_id"] and op["sha256"] == meta["sha256"]
        if response.is_success:
            assert op["operation_id"] == op_id and op["knowledge_id"] == kb.id
        return op

    async def reindex(
        self, kb: Base, member: Record, *, op_id: str | None = None, expected: Expected = 202
    ) -> Record:
        body = {
            "file_id": member["file_id"],
            "version_id": member["version_id"],
            "membership_etag": member["etag"],
        }
        return result(
            await self.request(
                "PUT",
                f"{kb.path}/reindex/{op_id or uid()}",
                expected,
                json=body,
            )
        )

    async def search(
        self, kb: Base, text: str, *, vector: bool = False, expected: Expected = 200, **options: Any
    ) -> Record:
        request = kb.query(text, vector=vector, **options)
        return result(await self.request("POST", kb.search(vector), expected, json=request))

    async def wait(
        self, kb: Base, op: Record, *, state: str = "published", timeout: float = 90
    ) -> Record:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            receipt = await self.get(kb.operation(op))
            assert receipt["operation_id"] == op["operation_id"]
            stage = receipt["state"]
            assert receipt["searchable"] == (stage == "published")
            if stage in ("failed", "published", "withdrawn", "superseded"):
                assert stage == state, f"expected {state}, got {stage}"
                if stage == "published":
                    assert receipt["generation_id"] and receipt["published_at"]
                    assert receipt["version_id"] == op["version_id"]
                if stage == "failed":
                    assert receipt["error"]["code"] and receipt["original_available"]
                return receipt
            assert stage in ("accepted", "processing", "indexing", "awaiting_publication")
            if stage != "accepted":
                assert receipt["stage"] and receipt["attempt"] > 0
            await asyncio.sleep(0.2)
        raise AssertionError(f"operation did not reach {state} within {timeout}s")

    async def detach(
        self, kb: Base, member: Record, *, key: str | None = None, expected: Expected = 200
    ) -> Record:
        return result(
            await self.request(
                "DELETE",
                kb.file(member),
                expected,
                headers={"If-Match": member["etag"], "Idempotency-Key": key or uid()},
            )
        )
