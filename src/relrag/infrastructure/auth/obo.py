"""Minimal HS256 OBO assertions for trusted local adapters."""

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any


class InvalidOBOAssertion(ValueError):
    """Raised when a delegated identity assertion is missing or invalid."""


@dataclass(frozen=True)
class ReindexTarget:
    """An Open WebUI admin delegates maintenance of exactly one KB membership."""

    collection_id: str
    knowledge_id: str
    file_id: str


@dataclass(frozen=True)
class OBOIdentity:
    principal_id: str
    actor: str
    issuer: str
    reindex_target: ReindexTarget | None = None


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
    return OBOIdentity(principal_id, actor, issuer, target)
