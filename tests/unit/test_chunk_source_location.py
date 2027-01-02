"""Persistence tests for per-chunk source coordinates."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from pgvector import Vector

from relrag.domain.entities import Chunk
from relrag.infrastructure.persistence.postgres.chunk_repository import PostgresChunkRepository


def test_chunk_repository_persists_and_reads_source_location() -> None:
    location = {"version": 1, "type": "spreadsheet_range", "sheet": "Data", "range": "B2:D2"}
    chunk = Chunk(
        id=uuid4(),
        pack_id=uuid4(),
        content="Row text",
        embedding=[0.1, 0.2],
        position=0,
        source_location=location,
    )

    class FakeCursor:
        rowcount = 1

        async def executemany(self, query, params):
            connection.calls.extend((query, row) for row in params)

        async def fetchall(self):
            return [
                (
                    chunk.id,
                    chunk.pack_id,
                    chunk.content,
                    chunk.embedding,
                    chunk.position,
                    location,
                )
            ]

    class FakeConnection:
        def __init__(self) -> None:
            self.calls = []

        @asynccontextmanager
        async def cursor(self):
            yield FakeCursor()

        async def execute(self, query, params=()):
            self.calls.append((query, params))
            return FakeCursor()

    connection = FakeConnection()
    repository = PostgresChunkRepository(connection)

    asyncio.run(repository.create_batch([chunk]))
    assert "UPDATE pack" in connection.calls[0][0]
    stored_query, stored_params = connection.calls[1]
    assert "source_location" in stored_query
    assert '"type": "spreadsheet_range"' in stored_params[-1]

    loaded = asyncio.run(repository.get_by_pack_id(chunk.pack_id))

    assert loaded[0].source_location == location


def test_empty_batch_does_not_open_cursor():
    chunks = []
    result = asyncio.run(PostgresChunkRepository(object()).create_batch(chunks))
    assert result is chunks


async def test_batch_streams_binary_vectors_in_order_without_a_commit():
    pack = uuid4()
    chunks = [
        Chunk(uuid4(), pack, "А\tБ", [0.1, 0.2], 0, {"type": "pdf", "page": 5}),
        Chunk(uuid4(), pack, "no anchor", [0.9, -0.3], 1),
    ]
    conn = MagicMock()
    conn.execute = AsyncMock()
    conn.execute.return_value.rowcount = 1
    cursor = conn.cursor.return_value.__aenter__.return_value
    cursor.executemany = AsyncMock()
    assert await PostgresChunkRepository(conn).create_batch(chunks) is chunks
    cursor.executemany.assert_awaited_once()
    statement, rows = cursor.executemany.await_args.args
    assert "INSERT INTO chunk" in statement
    assert iter(rows) is rows
    first, second = rows
    assert first == (
        chunks[0].id,
        pack,
        "А\tБ",
        Vector([0.1, 0.2]),
        0,
        '{"type": "pdf", "page": 5}',
    )
    assert second == (chunks[1].id, pack, "no anchor", Vector([0.9, -0.3]), 1, None)
    conn.commit.assert_not_called()


async def test_batch_failure_reaches_unit_of_work():
    conn = MagicMock()
    conn.execute = AsyncMock()
    conn.execute.return_value.rowcount = 1
    cursor = conn.cursor.return_value.__aenter__.return_value
    cursor.executemany = AsyncMock(side_effect=ValueError("bad row"))
    with pytest.raises(ValueError, match="bad row"):
        await PostgresChunkRepository(conn).create_batch([Chunk(uuid4(), uuid4(), "x", [1.0], 0)])
    conn.commit.assert_not_called()
