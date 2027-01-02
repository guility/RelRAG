"""Search API resource."""

import sys
from typing import Literal
from uuid import UUID

import falcon.asgi

from relrag.application.benchmark_embedding import BenchmarkEmbedding, InvalidBenchmarkEmbedding
from relrag.application.use_cases.search.hybrid_search import (
    HybridSearchInput,
    HybridSearchUseCase,
)
from relrag.domain.exceptions import PermissionDenied
from relrag.interfaces.api.errors import forbidden
from relrag.interfaces.api.middleware.auth import RequestUser
from relrag.interfaces.api.resources.knowledge import KnowledgeResource


def parse_benchmark_embedding(
    options: dict[str, object], user: RequestUser, knowledge_id: str | None,
) -> BenchmarkEmbedding | None:
    """Only the OBO middleware sets issuer for a trusted integration."""
    if "benchmark_embedding" not in options:
        return None
    if not getattr(user, "issuer", None) or user.user_id == "anonymous":
        raise falcon.HTTPForbidden()
    value = options["benchmark_embedding"]
    if (
        not knowledge_id
        or options.get("trace_search") is not True
        or options.get("retrieval_mode", "hybrid") not in ("hybrid", "vector")
        or not isinstance(value, str)
        or not 1 <= len(value) <= 32768
        or not value.isascii()
    ):
        raise ValueError("Invalid scoped benchmark request")
    return BenchmarkEmbedding(value, str(user.issuer), knowledge_id)


def parse_retrieval_options(options: dict[str, object]) -> tuple[str, bool, int | None, bool]:
    """Share the same defaults and validation across native and vector store searches."""
    mode = options.get("retrieval_mode", "hybrid")
    if not isinstance(mode, str) or mode not in {"hybrid", "vector", "fts", "trigram"}:
        raise ValueError("retrieval_mode must be hybrid, vector, fts, or trigram")
    instruction = options.get("use_query_instruction", True)
    if not isinstance(instruction, bool):
        raise ValueError("use_query_instruction must be a boolean")
    trace = options.get("trace_search", False)
    if not isinstance(trace, bool):
        raise ValueError("trace_search must be a boolean")
    if "ef_search" not in options:
        return mode, instruction, None, trace
    ef_search = options["ef_search"]
    if type(ef_search) is not int or not 40 <= ef_search <= 1000:
        raise ValueError("ef_search must be an integer between 40 and 1000")
    return mode, instruction, ef_search, trace


def parse_search_filters(filters: object) -> tuple[dict[str, object] | None, str | None]:
    """Reject predicates that the repository would skip and extract citation scope."""
    if filters is None:
        return None, None
    if not isinstance(filters, dict):
        raise ValueError("filters must be an object")

    knowledge_id = None
    for key, raw in filters.items():
        if not key.strip():
            raise ValueError("filter keys must not be empty")
        scoped_id = key == "knowledge_id" or (
            key == "external_ref_id" and "knowledge_id" in filters
        )
        spec = raw if isinstance(raw, dict) else {"eq": raw}
        if spec.keys() == {"eq"}:
            values = [spec["eq"]]
        elif spec.keys() == {"one_of"}:
            values = spec["one_of"]
            if not isinstance(values, list) or not values:
                raise ValueError("one_of filter requires a non-empty array")
        elif not scoped_id and spec and spec.keys() <= {"gte", "lte"}:
            values = list(spec.values())
        else:
            raise ValueError("unsupported filter or combination of filter operators")
        if scoped_id:
            if not all(isinstance(item, str) and item.strip() for item in values):
                raise ValueError(f"{key} filter requires non-empty strings")
            if key == "knowledge_id" and len(values) == 1:
                knowledge_id = values[0]
        elif not all(isinstance(item, (str, int, float)) for item in values):
            raise ValueError("filter values must be strings, numbers or booleans")
    return filters, knowledge_id


def authorize_managed_search(
    user: RequestUser, filters: dict[str, object] | None, knowledge_id: str | None
) -> bool:
    """Client filters can narrow a delegated read, never grant it."""
    target = getattr(user, "read_target", None)
    if target is None:
        return False
    if not knowledge_id or target.knowledge_id != knowledge_id:
        raise forbidden()
    if target.file_id:
        ref = (filters or {}).get("external_ref_id")
        if ref not in (target.file_id, {"eq": target.file_id}, {"one_of": [target.file_id]}):
            raise forbidden()
    return True


class SearchResource:
    """POST /v1/collections/{id}/search - hybrid search."""

    def __init__(self, hybrid_search: HybridSearchUseCase, knowledge: KnowledgeResource | None = None) -> None:
        self._hybrid_search = hybrid_search
        self._knowledge = knowledge

    async def on_post(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        collection_id: str,
    ) -> None:
        """Execute hybrid search."""
        user = getattr(req.context, "user", None)
        if not user:
            resp.status = falcon.HTTP_401
            resp.media = {"error": "Unauthorized"}
            return

        try:
            body = await req.get_media()
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
            query = body.get("query", "")
            vector_weight = body.get("vector_weight", 0.6)
            fts_weight = body.get("fts_weight", 0.25)
            trigram_weight = body.get("trigram_weight", 0.15)
            weights = (vector_weight, fts_weight, trigram_weight)
            if any(type(w) not in (int, float) or not 0 <= w <= sys.float_info.max for w in weights):
                raise ValueError("Weights must be finite non-negative numbers")
            limit = body.get("limit", 10)
            filters, requested_knowledge_id = parse_search_filters(body.get("filters"))
            candidate_limit = body.get("candidate_limit", 100)
            fusion = body.get("fusion", "rrf")
            retrieval_mode, use_query_instruction, ef_search, trace_search = parse_retrieval_options(body)
            benchmark = parse_benchmark_embedding(body, user, requested_knowledge_id)
            rrf_k = body.get("rrf_k", 60)
            trigram_threshold = body.get("trigram_threshold", 0.6)
            trigram_mode: Literal["word_similarity", "similarity"] = body.get("trigram_mode", "word_similarity")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("query must be a non-empty string")
            if not isinstance(fusion, str) or fusion not in {"rrf", "weighted"}:
                raise ValueError("fusion must be 'rrf' or 'weighted'")
            if not isinstance(trigram_mode, str) or trigram_mode not in {
                "similarity", "word_similarity"
            }:
                raise ValueError("trigram_mode must be similarity or word_similarity")
            if (
                isinstance(trigram_threshold, bool)
                or not isinstance(trigram_threshold, (float, int))
                or not 0 < trigram_threshold <= 1
            ):
                raise ValueError("trigram_threshold must be between 0 and 1")
            if type(limit) is not int or not 1 <= limit <= 100:
                raise ValueError("limit must be between 1 and 100")
            if type(candidate_limit) is not int or not 1 <= candidate_limit <= 1000:
                raise ValueError("candidate_limit must be between 1 and 1000")
            if type(rrf_k) is not int or not 1 <= rrf_k <= 1000:
                raise ValueError("rrf_k must be between 1 and 1000")
        except (falcon.MediaMalformedError, falcon.MediaNotFoundError):
            resp.status = falcon.HTTP_400
            resp.media = {"error": "Invalid request body"}
            return
        except ValueError as exc:
            resp.status = falcon.HTTP_400
            resp.media = {"error": str(exc)}
            return

        try:
            coll_id = UUID(collection_id)
        except ValueError:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "Invalid collection ID"}
            return

        if self._knowledge:
            page = await self._knowledge.search(req, coll_id, body, filters, limit)
            if page is not None:
                resp.media = page
                return
        try:
            results = await self._hybrid_search.execute(
                user.user_id,
                HybridSearchInput(
                    collection_id=coll_id,
                    query=query,
                    vector_weight=vector_weight,
                    fts_weight=fts_weight,
                    trigram_weight=trigram_weight,
                    limit=limit,
                    filters=filters,
                    allow_managed=authorize_managed_search(user, filters, requested_knowledge_id),
                    candidate_limit=candidate_limit,
                    fusion=fusion,
                    retrieval_mode=retrieval_mode,
                    use_query_instruction=use_query_instruction,
                    ef_search=ef_search,
                    trace_search=trace_search,
                    benchmark_embedding=benchmark,
                    rrf_k=rrf_k,
                    trigram_threshold=float(trigram_threshold),
                    trigram_mode=trigram_mode,
                ),
            )
            resp.media = {
                "results": [
                    {
                        "chunk_id": str(r.chunk_id),
                        "pack_id": str(r.pack_id),
                        "document_id": str(r.document_id),
                        "content": r.content,
                        "vector_score": round(r.vector_score, 6),
                        "fts_score": round(r.fts_score, 6),
                        "trigram_score": round(r.trigram_score, 6),
                        "score": round(r.score, 6),
                        "document_title": r.document_title,
                        "metadata": {
                            **r.metadata,
                            **(
                                {"knowledge_id": requested_knowledge_id}
                                if isinstance(requested_knowledge_id, str)
                                else {}
                            ),
                        },
                        "location": r.location,
                    }
                    for r in results
                ],
            }
            resp.status = falcon.HTTP_200
        except InvalidBenchmarkEmbedding:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "Invalid or expired benchmark embedding"}
        except PermissionDenied:
            raise forbidden() from None
