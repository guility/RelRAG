"""Independently scheduled searches over a pinned publication manifest."""

import asyncio
import math
from collections.abc import Iterable, Iterator
from uuid import UUID

from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from relrag.application.knowledge import Record, citation, conflict, missing, require, unavailable
from relrag.application.ports import EmbeddingProvider
from relrag.application.use_cases.embedding_validation import validate_embedding_batch
from relrag.config import Settings
from relrag.infrastructure.knowledge.catalogue import many, one

# Every branch reads the same immutable work IDs. In particular, a newer replay
# position in the second branch cannot make it see a different file revision.
_SCOPE = """
    FROM kb_manifest m JOIN kb_jobs j ON j.id=m.work_id
        JOIN kb_versions v ON v.id=j.version_id JOIN kb_segments s ON s.work_id=m.work_id
    WHERE m.knowledge_id=%(kb)s AND m.since<=%(epoch)s
      AND (m.until_epoch IS NULL OR m.until_epoch>%(epoch)s)
      AND (%(file)s::text IS NULL OR m.file_id::text=%(file)s)
"""
_LEXICAL = "plainto_tsquery('simple',%(query)s)"
_RANK = {
    "fts": (f"ts_rank_cd(s.terms,{_LEXICAL})", f"s.terms @@ {_LEXICAL}"),
    "vector": ("1 - (s.embedding <=> %(vector)s::vector)", "TRUE"),
    "trigram": (
        "word_similarity(%(query)s,s.content)",
        "word_similarity(%(query)s,s.content) >= 0.6",
    ),
}


async def _visible(conn: AsyncConnection, kb: UUID, epoch: int) -> None:
    # remote_flush is durable but does not guarantee that replay is complete.
    for delay in (0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32):
        if delay:
            await asyncio.sleep(delay)
        if await one(conn, "SELECT 1 FROM kb_base WHERE id=%s AND epoch>=%s", (kb, epoch)):
            break
    else:
        raise unavailable()


async def _rank(reader: AsyncConnectionPool, args: Record, signal: str) -> list[Record]:
    score, condition = _RANK[signal]
    async with reader.connection() as conn:
        await _visible(conn, args["kb"], args["epoch"])
        if signal == "vector" and await one(
            conn, "SELECT 1 " + _SCOPE + " AND s.embedding_space<>%(space)s LIMIT 1", args
        ):
            raise unavailable()
        select = (
            "SELECT m.file_id,j.version_id,v.filename,s.work_id,s.element_id,s.content,s.location,"
            + score
            + " AS score "
            + _SCOPE
            + " AND "
            + condition
        )
        if signal == "vector" and args["ef_search"] is not None:
            # Use the matching expression index only on an explicit breadth
            # request. A filtered graph walk can exhaust its budget before
            # finding enough eligible rows. Fall back to an exact scan then.
            dimensions = args["dimensions"]
            kind = "halfvec" if dimensions == 2048 else "vector"
            vector_type = f"{kind}({dimensions})"
            await conn.execute(
                "SELECT set_config('hnsw.ef_search', %s, true)", (str(args["ef_search"]),)
            )
            nearest = await many(
                conn,
                select
                + f" AND vector_dims(s.embedding)={dimensions}"
                + f" ORDER BY s.embedding::{vector_type} <=> %(vector)s::{vector_type}"
                + " LIMIT %(candidates)s",
                args,
            )
            if len(nearest) == args["candidates"]:
                return sorted(nearest, key=lambda item: (-item["score"], item["element_id"]))
        return await many(
            conn,
            select + " ORDER BY score DESC, s.element_id LIMIT %(candidates)s",
            args,
        )


def _hits(
    kb: UUID, branches: Iterable[tuple[str, list[Record]]], options: Record, limit: int
) -> Iterator[Record]:
    scores: dict[UUID, float] = {}
    items: dict[UUID, Record] = {}
    for signal, rows in branches:
        for rank, row in enumerate(rows, 1):
            key = row["element_id"]
            items[key] = row
            weight = options.get(
                signal + "_weight", {"vector": 0.6, "fts": 0.25, "trigram": 0.15}[signal]
            )
            score = float(row["score"])
            if not math.isfinite(score):
                raise unavailable()
            if options.get("fusion") != "weighted":
                score = 1 / (60 + rank)
            scores[key] = scores.get(key, 0) + weight * score
            require(math.isfinite(scores[key]), "Weight exceeds ranking range")
    for key in sorted(items, key=lambda k: (-scores[k], k))[:limit]:
        row = items[key]
        yield {
            "document_id": str(row["version_id"]),
            "pack_id": str(row["work_id"]),
            "chunk_id": str(key),
            "content": row["content"],
            "score": scores[key],
            "metadata": {
                "knowledge_id": str(kb),
                "external_ref_id": str(row["file_id"]),
                "source_file_name": row["filename"],
            },
            "location": row["location"],
            "citation": citation(kb, row),
        }


async def _rerank(
    reader: AsyncConnectionPool, query: str, candidates: list[Record], weight: float, fusion: str
) -> None:
    # Restrict spelling comparisons to the already authorized candidate set.
    async with reader.connection() as conn:
        rows = await many(
            conn,
            """
            SELECT element_id,word_similarity(%s,s.content) AS affinity
            FROM unnest(%s::uuid[],%s::uuid[]) AS c(work_id,element_id)
            JOIN kb_segments s USING(work_id,element_id) ORDER BY affinity DESC,element_id
        """,
            (
                query,
                [hit["pack_id"] for hit in candidates],
                [hit["chunk_id"] for hit in candidates],
            ),
        )
    if len(rows) != len(candidates):
        raise unavailable()
    by_id = {hit["chunk_id"]: hit for hit in candidates}
    for rank, row in enumerate(rows, 1):
        if row["affinity"] >= 0.6:
            bonus = row["affinity"] if fusion == "weighted" else 1 / (60 + rank)
            hit = by_id[str(row["element_id"])]
            hit["score"] += weight * bonus
            require(math.isfinite(hit["score"]))


def _vector(hit: Record) -> Record:
    return {
        "file_id": hit["document_id"],
        "filename": hit["metadata"]["source_file_name"],
        "score": hit["score"],
        "content": [{"type": "text", "text": hit["content"]}],
        "attributes": {
            **hit["metadata"],
            **{k: hit[k] for k in ("document_id", "pack_id", "chunk_id", "location", "citation")},
        },
    }


class PublishedSearch:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        reader: AsyncConnectionPool,
        domain: str,
        embeddings: EmbeddingProvider,
        settings: Settings,
    ) -> None:
        self.pool, self.reader, self.domain = pool, reader, domain
        self.embeddings, self.settings = embeddings, settings

    async def managed(self, collection: UUID) -> bool:
        async with self.pool.connection() as conn:
            return bool(await one(conn, "SELECT 1 FROM kb_base WHERE id=%s", (collection,)))

    async def element(self, row: Record, file: UUID, version: UUID, element_id: UUID) -> Record:
        kb = row["id"]
        async with self.reader.connection() as conn:
            await _visible(conn, kb, row["epoch"])
            item = await one(
                conn,
                """SELECT j.version_id,m.file_id,v.filename,s.element_id,s.content,s.location
                FROM kb_manifest m JOIN kb_jobs j ON j.id=m.work_id JOIN kb_versions v ON v.id=j.version_id
                LEFT JOIN kb_segments s ON s.work_id=j.id AND s.element_id=%s
                WHERE m.knowledge_id=%s AND m.file_id=%s AND m.since<=%s
                AND (m.until_epoch IS NULL OR m.until_epoch>%s)""",
                (element_id, kb, file, row["epoch"], row["epoch"]),
            )
        if not item:
            raise missing()
        if item["version_id"] != version or not item["element_id"]:
            raise conflict()
        return {
            "citation": citation(kb, item),
            "bibliography": {"title": item["filename"]},
            "text": item["content"],
        }

    async def execute(
        self, row: Record, query: str, file: str | None, limit: int, options: Record, vector: bool
    ) -> Record:
        mode = options.get("retrieval_mode", "hybrid")
        signals = ["vector", "fts"] if mode == "hybrid" else [mode]
        args = {
            "kb": row["id"],
            "epoch": row["epoch"],
            "query": query,
            "file": file,
            "candidates": options.get("candidate_limit", 100),
            "space": self.settings.embedding_space,
            "ef_search": options.get("ef_search"),
            "dimensions": self.settings.embedding_dimensions,
        }
        if "vector" in signals:
            prefix = (
                self.settings.embedding_query_prefix
                if options.get("use_query_instruction", True)
                else ""
            )
            vectors = await self.embeddings.embed([prefix + query])
            validate_embedding_batch(
                vectors, expected_count=1, expected_dimensions=self.settings.embedding_dimensions
            )
            require(any(vectors[0]), "Query has no vector features")
            args["vector"] = str(vectors[0])
        result = await asyncio.gather(
            *(_rank(self.reader, args, s) for s in signals), return_exceptions=True
        )
        if any(isinstance(branch, BaseException) for branch in result):
            raise unavailable()
        rerank = options.get("trigram_rerank_limit", args["candidates"]) if mode == "hybrid" else 0
        hits = list(
            _hits(
                row["id"],
                zip(
                    signals, (branch for branch in result if isinstance(branch, list)), strict=True
                ),
                options,
                max(limit, rerank),
            )
        )
        if hits and rerank and options.get("trigram_weight", 0.15):
            await _rerank(
                self.reader,
                query,
                hits[:rerank],
                options.get("trigram_weight", 0.15),
                options.get("fusion", "rrf"),
            )
            hits.sort(key=lambda hit: (-hit["score"], hit["chunk_id"]))
        hits = hits[:limit]
        page = {"generation_id": str(row["generation"])}
        if vector:
            return dict(
                **page,
                object="vector_store.search_results.page",
                search_query=query,
                data=[_vector(hit) for hit in hits],
                has_more=False,
                next_page=None,
            )
        return dict(**page, results=hits)
