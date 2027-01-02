"""Control the outbound ASGI boundary to hold, cancel or finish a live range transfer."""

import asyncio
from contextlib import suppress
from typing import Any

from .client import Actor, Base, Record


class HoldResponse:
    """Pass through real requests. Hold the first selected response event until released."""

    def __init__(
        self, app: Any, *, after_first_chunk: bool = False, path: str = "/original"
    ) -> None:
        self.app = app
        self.path = path
        self.event = "http.response.body" if after_first_chunk else "http.response.start"
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.bytes_sent = 0

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if not scope["path"].endswith(self.path) or self.entered.is_set():
            await self.app(scope, receive, send)
            return

        async def gated(message: Record) -> None:
            if message["type"] == self.event and not self.entered.is_set():
                if self.event == "http.response.body":
                    assert message["more_body"] and message["body"]
                    await send(message)
                    self.bytes_sent += len(message["body"])
                    self.entered.set()
                    await self.release.wait()
                    return
                self.entered.set()
                await self.release.wait()
            await send(message)
            self.bytes_sent += len(message.get("body", b""))

        await self.app(scope, receive, gated)


async def revoke_during_range(
    owner: Actor,
    reader: Actor,
    kb: Base,
    op: Record,
    gate: HoldResponse,
    data: bytes,
    *,
    cancel: bool,
) -> None:
    """C02. The reader uses HoldResponse, the admin reaches the same app directly."""
    await owner.grant(kb, (reader, "viewer"))
    path = kb.version(op) + "/original"
    policy = kb.path + "/permissions"
    etag = (await owner.request("GET", policy)).headers["etag"]
    transfer = asyncio.create_task(reader.request("GET", path, 206, headers={"Range": "bytes=1-"}))
    try:
        async with asyncio.timeout(10):
            await gate.entered.wait()
            revoke = asyncio.create_task(
                owner.request(
                    "PUT",
                    policy,
                    headers={"If-Match": etag},
                    json={"grants": {owner.subject: "admin"}},
                )
            )
            try:
                while (await owner.request("GET", policy, (200, 503))).status_code == 200:
                    assert not revoke.done()
                    await asyncio.sleep(0.02)
                assert not revoke.done()
                async with asyncio.timeout(2):
                    await owner.request(
                        "PUT",
                        policy,
                        503,
                        headers={"If-Match": etag},
                        json={"grants": {owner.subject: "admin"}},
                    )
                if cancel:
                    transfer.cancel()
                    with suppress(asyncio.CancelledError):
                        await transfer
                    assert transfer.cancelled()
                else:
                    gate.release.set()
                    assert (await transfer).content == data[1:]
                await revoke
                sent = gate.bytes_sent
                await reader.request("GET", path, (403, 404), headers={"Range": "bytes=1-"})
                assert gate.bytes_sent == sent
                assert (await owner.get(policy))["grants"] == {owner.subject: "admin"}
            finally:
                if not revoke.done():
                    revoke.cancel()
                await asyncio.gather(revoke, return_exceptions=True)
    finally:
        gate.release.set()
        if not transfer.done():
            transfer.cancel()
        await asyncio.gather(transfer, return_exceptions=True)
