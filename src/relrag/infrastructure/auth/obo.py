"""Minimal HS256 OBO assertions for trusted local adapters."""

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any

from relrag.application.dto.read_target import ReadTarget


class InvalidOBOAssertion(ValueError):
    """Raised when a delegated identity assertion is missing or invalid."""


@dataclass(frozen=True)
class ReindexTarget:
    """An Open WebUI admin delegates maintenance of exactly one KB membership."""

    collection_id: str
    knowledge_id: str
    file_id: str


@dataclass(frozen=True)
class RemovalTarget:
    """One managed upload after the adapter checked the last local membership."""

    collection_id: str
    knowledge_id: str
    file_id: str
    keep_blob: bool = False
    action: str = "trash"


@dataclass(frozen=True)
class ChunkingTarget:
    collection_id: str
    knowledge_id: str


@dataclass(frozen=True)
class OBOIdentity:
    principal_id: str
    actor: str
    issuer: str
    reindex_target: ReindexTarget | None = None
    chunking_target: ChunkingTarget | None = None
    read_target: ReadTarget | None = None
    removal_target: RemovalTarget | None = None


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _decode_segment(value: str) -> bytes:
    try:
        return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    except Exception as exc:
        raise InvalidOBOAssertion("Malformed OBO assertion") from exc


def issue_obo_assertion(
    *,
    principal_id: str,
    actor: str,
    issuer: str,
    secret: str,
    audience: str = "relrag-search",
    ttl_seconds: int = 120,
    reindex_target: ReindexTarget | None = None,
    chunking_target: ChunkingTarget | None = None,
    read_target: ReadTarget | None = None,
    removal_target: RemovalTarget | None = None,
) -> str:
    """Sign a short-lived assertion after the adapter has authenticated its caller."""
    if len(secret.encode("utf-8")) < 32:
        raise ValueError("RELRAG_OBO_HMAC_SECRET must be at least 32 bytes")
    if not principal_id.strip() or not actor.strip() or not issuer.strip():
        raise ValueError("OBO principal, actor and issuer are required")
    if not 1 <= ttl_seconds <= 300:
        raise ValueError("OBO assertion TTL must be between 1 and 300 seconds")
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "iss": issuer,
        "aud": audience,
        "sub": principal_id,
        "act": actor,
        "iat": now,
        "exp": now + ttl_seconds,
        "jti": secrets.token_urlsafe(18),
    }
    if removal_target:
        if read_target or chunking_target or reindex_target:
            raise ValueError("Only one maintenance scope may be delegated")
        payload.update(
            scope="knowledge:remove", collection_id=removal_target.collection_id,
            knowledge_id=removal_target.knowledge_id, file_id=removal_target.file_id,
            keep_blob=removal_target.keep_blob, action=removal_target.action,
        )
    if read_target:
        if chunking_target or reindex_target:
            raise ValueError("Read and maintenance grants are mutually exclusive")
        payload.update(scope="knowledge:read", collection_id=read_target.collection_id,
                       knowledge_id=read_target.knowledge_id, file_id=read_target.file_id)
    if chunking_target:
        if reindex_target:
            raise ValueError("Only one maintenance scope may be delegated")
        payload.update(scope="knowledge:chunking", collection_id=chunking_target.collection_id,
                       knowledge_id=chunking_target.knowledge_id)
    if reindex_target:
        payload.update(
            scope="knowledge:reindex",
            collection_id=reindex_target.collection_id,
            knowledge_id=reindex_target.knowledge_id,
            file_id=reindex_target.file_id,
        )
    signing_input = f"{_b64url(json.dumps(header, separators=(',', ':')).encode())}." \
                    f"{_b64url(json.dumps(payload, separators=(',', ':')).encode())}"
    signature = hmac.new(secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64url(signature)}"


def verify_obo_assertion(
    token: str,
    *,
    secret: str,
    audience: str = "relrag-search",
    allowed_issuers: set[str] | None = None,
    now: int | None = None,
) -> OBOIdentity:
    """Verify signature, audience, trusted issuer and short lifetime."""
    if len(secret.encode("utf-8")) < 32:
        raise InvalidOBOAssertion("OBO assertion verification is not configured")
    try:
        header_segment, payload_segment, signature_segment = token.split(".")
        signing_input = f"{header_segment}.{payload_segment}"
        header: Any = json.loads(_decode_segment(header_segment))
        payload: Any = json.loads(_decode_segment(payload_segment))
        supplied = _decode_segment(signature_segment)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise InvalidOBOAssertion("Malformed OBO assertion") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256" or header.get("typ") != "JWT":
        raise InvalidOBOAssertion("Unsupported OBO assertion algorithm")
    expected = hmac.new(secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
    if not hmac.compare_digest(expected, supplied):
        raise InvalidOBOAssertion("Invalid OBO assertion signature")
    if not isinstance(payload, dict):
        raise InvalidOBOAssertion("Invalid OBO assertion payload")

    issuer = payload.get("iss")
    principal_id = payload.get("sub")
    actor = payload.get("act")
    issued_at = payload.get("iat")
    expires_at = payload.get("exp")
    if (
        not isinstance(issuer, str) or not issuer.strip()
        or not isinstance(principal_id, str) or not principal_id.strip()
        or not isinstance(actor, str) or not actor.strip()
    ):
        raise InvalidOBOAssertion("OBO assertion is missing identity claims")
    if not isinstance(payload.get("jti"), str) or not payload["jti"]:
        raise InvalidOBOAssertion("OBO assertion is missing jti")
    if payload.get("aud") != audience:
        raise InvalidOBOAssertion("OBO assertion audience mismatch")
    if allowed_issuers is not None and issuer not in allowed_issuers:
        raise InvalidOBOAssertion("OBO assertion issuer is not trusted")
    if not isinstance(issued_at, int) or not isinstance(expires_at, int):
        raise InvalidOBOAssertion("OBO assertion timestamps are invalid")
    current_time = int(time.time()) if now is None else now
    if issued_at > current_time + 5 or expires_at <= current_time:
        raise InvalidOBOAssertion("OBO assertion is not currently valid")
    if expires_at <= issued_at or expires_at - issued_at > 300:
        raise InvalidOBOAssertion("OBO assertion lifetime is invalid")

    target = None
    if payload.get("scope") == "knowledge:reindex":
        fields = ("collection_id", "knowledge_id", "file_id")
        if not all(isinstance(payload.get(key), str) and payload[key].strip() for key in fields):
            raise InvalidOBOAssertion("Missing reindex target")
        target = ReindexTarget(**{key: payload[key] for key in fields})
    chunking = None
    if payload.get("scope") == "knowledge:chunking":
        if not all(isinstance(payload.get(k), str) and payload[k].strip()
                   for k in ("collection_id", "knowledge_id")):
            raise InvalidOBOAssertion("Missing chunking settings target")
        chunking = ChunkingTarget(payload["collection_id"], payload["knowledge_id"])
    read = None
    if payload.get("scope") == "knowledge:read":
        collection, kb, file_id = (payload.get(k) for k in ("collection_id", "knowledge_id", "file_id"))
        if (
            issuer != "relrag-obo/open-webui" or actor != "open-webui"
            or not isinstance(collection, str) or not collection.strip()
            or (kb is None and file_id is None)
            or any(not isinstance(v, str) or not v.strip() for v in (kb, file_id) if v is not None)
        ):
            raise InvalidOBOAssertion("Invalid managed read target")
        read = ReadTarget(collection, kb, file_id)
    removal = None
    if payload.get("scope") == "knowledge:remove":
        fields = ("collection_id", "knowledge_id", "file_id")
        if (
            issuer != "relrag-obo/open-webui" or actor != "open-webui"
            or not all(isinstance(payload.get(k), str) and payload[k].strip() for k in fields)
            or not isinstance(payload.get("keep_blob"), bool)
            or payload.get("action") not in ("trash", "restore")
        ):
            raise InvalidOBOAssertion("Invalid managed removal target")
        removal = RemovalTarget(
            payload["collection_id"], payload["knowledge_id"], payload["file_id"], payload["keep_blob"],
            payload["action"],
        )
    return OBOIdentity(principal_id, actor, issuer, target, chunking, read, removal)
