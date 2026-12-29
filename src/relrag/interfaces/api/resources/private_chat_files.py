"""RelRAG extraction and retrieval for an owner's individual chat attachments.

These rows are deliberately outside document/pack/collection. An unfiltered
public collection search must never be able to retrieve a private attachment.
"""

import asyncio
import base64
import hashlib
import mimetypes
import os
import re
from uuid import UUID

import falcon.asgi

from relrag.application.dto.chunking_config import ChunkingConfig
from relrag.application.dto.parsed_document import ParseFile, ParseResult
from relrag.application.ports import Chunker, EmbeddingProvider
from relrag.application.ports.chat_files import AttachmentSession, ChatFiles
from relrag.application.use_cases.document.source_locations import (
    anchored_chunks,
    passages_in_window,
)
from relrag.application.use_cases.embedding_validation import validate_embedding_batch
from relrag.config import Settings, get_settings
from relrag.domain.exceptions import EmbeddingsUnavailable, VisionUnavailable
from relrag.domain.value_objects import ChunkingStrategy
from relrag.interfaces.api.errors import unavailable
from relrag.interfaces.api.resources.private_memories import private_owner

MAX_BYTES = int(os.getenv("RELRAG_S3_MAX_OBJECT_MB", "100")) * 1024 * 1024

_Location = dict[str, object] | None
_SearchRow = tuple[int, str, _Location, float, float]


def _rerank(rows: list[_SearchRow], limit: int) -> list[tuple[int, str, _Location, float]]:
    """Fuse cosine and full-text ranks. Keep the cosine score for the citation UI."""
    text_ranks: dict[float, int] = {}
    for rank, score in enumerate(sorted((row[4] for row in rows), reverse=True), 1):
        if score > 0:
            text_ranks.setdefault(score, rank)  # Ties receive the same rank.

    def reciprocal_rank(item: tuple[int, _SearchRow]) -> float:
        rank, row = item
        text_rank = text_ranks.get(row[4])
        return 1 / (60 + rank) + (1 / (60 + text_rank) if text_rank else 0)

    ranked = sorted(enumerate(rows, 1), key=reciprocal_rank, reverse=True)
    return [row[:4] for _, row in ranked[:limit]]


class PrivateChatFiles:
    def __init__(
        self,
        store: ChatFiles,
        embeddings: EmbeddingProvider,
        chunker: Chunker,
        dimensions: int,
        parser: ParseFile,
        *,
        query_prefix: str = "",
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self._parse_file = parser
        self.embeddings = embeddings
        self.chunker = chunker
        self.dimensions = dimensions
        self._query_prefix = query_prefix
        self._profile = settings or get_settings()

    def _compatible(self, space: str | None) -> bool:
        if space is None:
            return self._profile.accept_legacy_embeddings
        return space == self._profile.embedding_space

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            vectors = await self.embeddings.embed(texts)
            validate_embedding_batch(
                vectors, expected_count=len(texts), expected_dimensions=self.dimensions
            )
            return vectors
        except ValueError as exc:
            raise EmbeddingsUnavailable("Invalid embedding response") from exc

    def _extract(self, data: bytes, name: str) -> tuple[ParseResult, list[str], list[_Location]]:
        parsed = self._parse_file(data, name, mimetypes.guess_type(name)[0])
        config = ChunkingConfig(1000, 150, ChunkingStrategy.RECURSIVE)
        chunks, anchors = anchored_chunks(
            parsed.text, parsed.source_segments, lambda text: self.chunker.chunk(text, config)
        )
        if not chunks:
            raise ValueError("Empty document")
        return parsed, chunks, anchors

    async def on_put(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, file_id: UUID
    ) -> None:
        owner = private_owner(req)
        if req.content_length and req.content_length > (MAX_BYTES + 2) // 3 * 4 + 8192:
            raise falcon.HTTPContentTooLarge()
        body = await req.get_media()
        if not isinstance(body, dict) or set(body) != {"filename", "content_base64"}:
            raise falcon.HTTPBadRequest()
        name = body["filename"]
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(body["content_base64"], str)
        ):
            raise falcon.HTTPBadRequest()
        try:
            data = base64.b64decode(body["content_base64"], validate=True)
        except ValueError as exc:
            raise falcon.HTTPBadRequest() from exc
        if len(data) > MAX_BYTES:
            raise falcon.HTTPContentTooLarge()
        digest = hashlib.sha256(data).digest()
        try:
            parsed, chunks, anchors = await asyncio.to_thread(self._extract, data, name)
        except VisionUnavailable as exc:
            raise unavailable(str(exc)) from None
        except (ValueError, UnicodeError, OSError) as exc:
            raise falcon.HTTPUnprocessableEntity(description="Unable to parse document") from exc

        # Expose extraction while embeddings are pending. No DB connection is held
        # across the embedding request. A retry may only index the same file version.
        async with self.store.session() as conn:
            row = await conn.prepare(owner, file_id, digest, parsed)
        if not row:
            raise falcon.HTTPConflict(description="Attachment changed")
        # Publish a replacement only after successful embedding. Preserve the
        # previous revision and its preview if preparation fails or the owner changes.
        # A ready attachment may have been indexed without images or with an older model.
        changed = (
            parsed.image_source_hash is not None
            and row[2] != hashlib.sha256(parsed.text.encode()).digest()
        )
        if row[0] != "ready" or not self._compatible(row[1]) or changed:
            try:
                vectors = await self._embed([self._profile.embedding_document_prefix + t for t in chunks])
                async with self.store.session() as conn:
                    if not await conn.publish(
                        owner, file_id, digest, parsed, self._profile.embedding_space,
                        row, chunks, anchors, vectors
                    ):
                        await self._require_ready(conn, owner, file_id)
            except Exception:
                async with self.store.session() as conn:
                    await conn.fail(owner, file_id, digest)
                raise
        resp.media = {"status": "ready", "content": parsed.text}

    async def _require_ready(self, conn: AttachmentSession, owner: str, file_id: UUID) -> None:
        row = await conn.state(owner, file_id)
        if not row:
            raise falcon.HTTPNotFound()
        if row[0] != "ready":
            raise falcon.HTTPConflict(description="Private index not ready")
        if not self._compatible(row[1]):
            raise falcon.HTTPConflict(description="Reindex this attachment with the current model revision")

    async def on_get(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, file_id: UUID
    ) -> None:
        owner = private_owner(req)
        view = req.get_param("view") or "content"
        if view not in ("status", "content", "passages", "preview"):
            raise falcon.HTTPBadRequest()
        async with self.store.session() as conn:
            row = await conn.read(owner, file_id, view)
            if not row:
                raise falcon.HTTPNotFound()
            state, text, preview, has_preview = row
            if view == "status":
                resp.media = {"status": state, "has_text": True, "has_preview": has_preview}
            elif view == "preview":
                if preview is None:
                    raise falcon.HTTPNotFound()
                resp.content_type = "application/octet-stream"
                resp.data = bytes(preview)
            elif view == "passages":
                if state != "ready":
                    raise falcon.HTTPConflict(description="Private index not ready")
                start = req.get_param_as_int("start", min_value=0, default=0)
                end = req.get_param_as_int("end", min_value=start, default=start + 5000)
                chunks = await conn.passages(owner, file_id)
                resp.media = {
                    "passages": list(
                        passages_in_window(
                            text, chunks, start, min(end, start + 50000)
                        )
                    )
                }
            else:
                resp.media = {"content": text}

    async def on_post_search(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, file_id: UUID
    ) -> None:
        owner = private_owner(req)
        body = await req.get_media()
        if not isinstance(body, dict) or set(body) - {"query", "limit"}:
            raise falcon.HTTPBadRequest()
        query, limit = body.get("query"), body.get("limit", 10)
        if (
            not isinstance(query, str)
            or not query.strip()
            or type(limit) is not int
            or not 1 <= limit <= 100
        ):
            raise falcon.HTTPBadRequest()
        async with self.store.session() as conn:
            await self._require_ready(conn, owner, file_id)
        (vector,) = await self._embed([self._query_prefix + query])
        language = "russian" if re.search("[а-яё]", query.casefold()) else "english"
        terms = list(dict.fromkeys(re.findall(r"\w+(?:-\w+)*", query.casefold())))[:64]
        async with self.store.session() as conn:
            # Validate and lock the revision again after releasing the connection for embedding.
            await self._require_ready(conn, owner, file_id)
            rows = await conn.nearest(owner, file_id, vector, self.dimensions, limit, language, terms)
        if not rows:
            raise falcon.HTTPNotFound()
        if rows[0][3] is None:
            raise falcon.HTTPConflict(description="Attachment needs reindexing")
        resp.media = {
            "data": [
                {"chunk_id": str(pos), "content": text, "location": loc, "score": score}
                for pos, text, loc, score in _rerank(rows, limit)
            ]
        }

    async def on_delete(
        self, req: falcon.asgi.Request, resp: falcon.asgi.Response, file_id: UUID
    ) -> None:
        owner = private_owner(req)
        async with self.store.session() as conn:
            await conn.delete(owner, file_id)
        resp.media = {"status": True}
