"""Pool lifespan middleware - opens pool on startup, closes on shutdown."""

from collections.abc import Mapping
from typing import Any, Protocol


class ConnectionPool(Protocol):
    async def open(self) -> None: ...
    async def close(self) -> None: ...


class PoolLifespanMiddleware:
    """Middleware that opens the connection pool on startup and closes on shutdown."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    async def process_startup(
        self, scope: Mapping[str, Any], event: Mapping[str, Any]
    ) -> None:
        """Open pool when ASGI server starts."""
        await self._pool.open()

    async def process_shutdown(
        self, scope: Mapping[str, Any], event: Mapping[str, Any]
    ) -> None:
        """Close pool when ASGI server shuts down."""
        await self._pool.close()
