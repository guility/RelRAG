"""Short-lived, stateless reuse of the warm-up vector across RelRAG workers."""

import base64
import json
import struct
from dataclasses import dataclass

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


class InvalidBenchmarkEmbedding(ValueError):
    """Reject expired or mismatched runs without silently calling the model again."""


@dataclass(frozen=True, repr=False)
class BenchmarkEmbedding:
    token: str
    issuer: str
    knowledge_id: str

    def cipher(self, secret: str, *scope: object) -> Fernet:
        # A distinct key per authorized search prevents replay across query or index changes.
        if len(secret.encode()) < 32:
            raise InvalidBenchmarkEmbedding
        context = json.dumps(("relrag/benchmark/v1", self.issuer, self.knowledge_id, *scope))
        key = HKDF(
            algorithm=hashes.SHA256(), length=32, salt=None, info=context.encode()
        ).derive(secret.encode())
        return Fernet(base64.urlsafe_b64encode(key))

    def restore(self, cipher: Fernet, dimensions: int) -> list[float]:
        try:
            raw = cipher.decrypt(self.token, ttl=120)
            return list(struct.unpack(f"!{dimensions}d", raw))
        except (InvalidToken, struct.error, ValueError):
            raise InvalidBenchmarkEmbedding from None

    @staticmethod
    def prepare(cipher: Fernet, embedding: list[float]) -> str:
        # Preserve the provider's exact Python floats, including close scoring ties.
        return cipher.encrypt(struct.pack(f"!{len(embedding)}d", *embedding)).decode("ascii")
