"""Immutable originals in the unversioned, permanent S3 bucket."""

import asyncio
import base64
import re
from collections.abc import AsyncGenerator, AsyncIterator
from typing import BinaryIO
from uuid import UUID

from relrag.infrastructure.s3_ingestion.config import S3DomainConfig
from relrag.infrastructure.s3_ingestion.worker import _make_client


class RangeStream(AsyncIterator[bytes]):
    """Prefetched first block for transports which commit status before iteration."""

    def __init__(self, first: bytes, rest: AsyncGenerator[bytes, None]) -> None:
        self._first = first
        self._rest = rest

    async def __anext__(self) -> bytes:
        if self._first:
            first, self._first = self._first, b""
            return first
        return await anext(self._rest)

    async def aclose(self) -> None:
        self._first = b""
        await self._rest.aclose()

    # Falcon awaits close() when the HTTP send loop exits early.
    close = aclose


class Originals:
    """All keys are server-assigned, single-use storage incarnations."""

    def __init__(self, domain: S3DomainConfig) -> None:
        self._bucket = domain.blob_bucket
        self.domain = domain.name
        self.prefix = f"knowledge/{domain.name}/"
        self._client = _make_client(domain)

    def _check(self, key: str) -> None:
        suffix = key.removeprefix(self.prefix)
        if suffix == key or not re.fullmatch(r"[a-f0-9-]{32,36}", suffix):
            raise ValueError("Unexpected storage namespace")
        UUID(suffix)

    async def put(self, key: str, stream: BinaryIO, size: int, sha256: str) -> None:
        """One bounded PUT. Verify the destination before acknowledging acceptance."""
        self._check(key)
        await asyncio.to_thread(
            self._client.put_object,
            Bucket=self._bucket,
            Key=key,
            Body=stream,
            ContentLength=size,
            ChecksumSHA256=base64.b64encode(bytes.fromhex(sha256)).decode("ascii"),
            Metadata={"sha256": sha256},
            IfNoneMatch="*",
        )
        result = await asyncio.to_thread(self._client.head_object, Bucket=self._bucket, Key=key)
        if result["ContentLength"] != size or result.get("Metadata", {}).get("sha256") != sha256:
            raise OSError("Stored original failed verification")

    async def open_range(self, key: str, start: int, end: int) -> RangeStream:
        chunks = self.read(key, start, end)
        return RangeStream(await anext(chunks), chunks)

    async def read(self, key: str, start: int, end: int) -> AsyncGenerator[bytes, None]:
        """Never send a full object when a range was requested."""
        self._check(key)
        if start < 0 or start > end:
            raise ValueError("Invalid byte range")
        remaining = end - start + 1
        response = await asyncio.to_thread(
            self._client.get_object, Bucket=self._bucket, Key=key, Range=f"bytes={start}-{end}"
        )
        stream = response["Body"]
        try:
            if response["ContentLength"] != remaining or not (
                response.get("ContentRange") or ""
            ).startswith(f"bytes {start}-{end}/"):
                raise OSError("Unexpected S3 range response")
            while remaining:
                part: bytes = await asyncio.to_thread(stream.read, min(remaining, 256 * 1024))
                if not part:
                    raise OSError("Incomplete original")
                remaining -= len(part)
                yield part
        finally:
            stream.close()

    async def delete(self, key: str) -> None:
        """Retrying a timed out DELETE cannot touch any later upload."""
        self._check(key)
        await asyncio.to_thread(self._client.delete_object, Bucket=self._bucket, Key=key)
