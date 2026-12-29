"""Identities and the exact delegated operation allowed for a request."""

from dataclasses import dataclass
from typing import Protocol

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


class VerifyAssertion(Protocol):
    def __call__(
        self, token: str, *, secret: str, audience: str, allowed_issuers: set[str] | None
    ) -> OBOIdentity: ...


class Principal(Protocol):
    user_id: str
    email: str | None
    username: str | None


class IdentityProvider(Protocol):
    def decode_token(self, token: str) -> Principal | None: ...
