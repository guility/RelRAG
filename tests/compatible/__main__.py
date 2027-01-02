"""Run only against an isolated test instance. Requires two real principals."""

import argparse
import asyncio
import json
import os

import httpx

from .client import Actor
from .lifecycle import lifecycle
from .load import load


async def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("lifecycle", "load"))
    parser.add_argument(
        "--schema", action="store_true", help="validate examples and live lifecycle responses"
    )
    parser.add_argument("--files", type=int, default=16, help="uploads per stream")
    parser.add_argument("--reads", type=int, default=30, help="baseline searches per route")
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions must be enabled")
    if os.environ.get("RELRAG_TEST_DISPOSABLE") != "yes":
        parser.error("this check creates new knowledge bases on a disposable server")
    url = httpx.URL(os.environ["RELRAG_TEST_URL"])
    if url.userinfo or url.query or url.fragment or not url.path.rstrip("/").endswith("/v1"):
        parser.error("use an API root ending in /v1 without embedded credentials or parameters")
    if url.scheme != "https" and not (
        url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"}
    ):
        parser.error("use HTTPS outside loopback")
    key = os.environ.get("RELRAG_TEST_LITELLM_KEY")
    async with httpx.AsyncClient(base_url=url, timeout=30, follow_redirects=False) as http:
        if args.schema:
            if args.check != "lifecycle":
                parser.error("schema validation changes measured latency, run it separately")
            from .schema import Schema

            checker = Schema()
            http.event_hooks["response"].append(checker.response)

        def actor(role: str) -> Actor:
            subject = os.environ[f"RELRAG_TEST_{role}_SUBJECT"]
            token = os.environ[f"RELRAG_TEST_{role}_TOKEN"]

            def headers() -> dict[str, str]:
                if not key:
                    return {"Authorization": f"Bearer {token}"}
                return {
                    "Authorization": f"Bearer {key}",
                    "X-Pass-X-RelRAG-OBO": token,
                    "X-Pass-Cache-Control": "no-cache, no-store",
                }

            return Actor(http, subject, headers, prefix="X-Pass-" if key else "")

        owner, second = actor("OWNER"), actor("SECOND")
        assert owner.subject != second.subject
        if args.check == "load":
            report = await load(owner, second, files=args.files, reads=args.reads)
            print(json.dumps(report, indent=2))
        else:
            await lifecycle(owner, second, raw=not key)
            if args.schema:
                print(
                    f"{checker.example_count} examples and {sum(checker.responses.values())} HTTP responses verified"
                )


if __name__ == "__main__":
    asyncio.run(run())
