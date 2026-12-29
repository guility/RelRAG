"""Local, unprivileged notification of committed Open WebUI manifest keys.

Only a UUID crosses this socket. The worker resolves the current version from
its own bucket. Lost hints are recovered by the existing full reconciliation.
"""

import asyncio
import logging
import socket
import sys
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from relrag.infrastructure.s3_ingestion.polling import _enqueue

if TYPE_CHECKING:
    from relrag.infrastructure.s3_ingestion.worker import S3IngestionWorker

log = logging.getLogger(__name__)
SOCKET = Path("/var/lib/relrag/write-buffer/manifest.sock")
active: ContextVar[bool] = ContextVar("clinical_upload", default=False)


async def accept(worker: "S3IngestionWorker", ref: str) -> None:
    if str(UUID(ref)) != ref:
        raise ValueError("Invalid file ID")
    key = f"__relrag_refs/openwebui/{ref}.json"
    page = await asyncio.to_thread(
        worker.s3.list_object_versions, Bucket=worker.domain.ingress_bucket, Prefix=key, MaxKeys=8
    )
    for version in page.get("Versions", []):
        if version["Key"] == key and version.get("IsLatest") and version.get("VersionId"):
            await _enqueue(worker, [(key, str(version["VersionId"]))], bulk=True)
            worker.wake.set()
            break


async def listen(worker: "S3IngestionWorker") -> None:
    async def receive(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.readline():
                try:
                    await accept(worker, data.decode("ascii").strip())
                except Exception:
                    log.exception("Manifest hint failed, S3 polling will retry")
        finally:
            writer.close()
            await writer.wait_closed()

    async with await asyncio.start_unix_server(receive, path=SOCKET, limit=128) as server:
        SOCKET.chmod(0o600)
        await server.serve_forever()


def send() -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(5)
        client.connect(str(SOCKET))
        for line in sys.stdin:
            ref = str(UUID(line.strip()))
            client.sendall((ref + "\n").encode("ascii"))


if __name__ == "__main__":
    send()
