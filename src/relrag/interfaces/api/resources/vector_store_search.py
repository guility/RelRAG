"""OpenAI-compatible vector-store search adapter for LiteLLM."""

from uuid import UUID

import falcon.asgi

from relrag.application.benchmark_embedding import InvalidBenchmarkEmbedding
from relrag.application.use_cases.search.hybrid_search import (
    HybridSearchInput,
    HybridSearchUseCase,
)
from relrag.domain.exceptions import PermissionDenied
from relrag.interfaces.api.errors import forbidden
from relrag.interfaces.api.resources.knowledge import KnowledgeResource
from relrag.interfaces.api.resources.search import (
    authorize_managed_search,
    parse_benchmark_embedding,
    parse_retrieval_options,
    parse_search_filters,
)


def _native_filters(filters: object) -> object:
    """Translate Vector Store comparisons only. Native properties may also be named type/key/value."""
    if not isinstance(filters, dict) or len(filters) < 2:
        return filters
    op = filters.get("type")
    key = filters.get("key")
    if op in ("and", "or") and "filters" in filters:
        raise ValueError("compound filters are not supported")
    comparison = op in ("eq", "ne", "in", "nin", "gt", "gte", "lt", "lte")
    if key != "knowledge_id" and not (comparison and ("key" in filters or "value" in filters)):
        return filters
    if filters.keys() != {"type", "key", "value"}:
        raise ValueError("comparison filters require only type, key and value")
    if not isinstance(key, str) or op not in ("eq", "in", "gte", "lte"):
        raise ValueError("unsupported comparison filter key or type")
    return {key: {"one_of" if op == "in" else op: filters["value"]}}


class VectorStoreSearchResource:
    """Expose RelRAG hybrid search as ``POST /v1/vector_stores/{id}/search``."""

    def __init__(self, hybrid_search: HybridSearchUseCase, knowledge: KnowledgeResource | None = None) -> None:
        self._hybrid_search = hybrid_search
        self._knowledge = knowledge

    async def on_post(
        self,
        req: falcon.asgi.Request,
        resp: falcon.asgi.Response,
        vector_store_id: str,
    ) -> None:
        req.context.knowledge_profile = self._knowledge is not None
        user = getattr(req.context, "user", None)
        if not user:
            resp.status = falcon.HTTP_401
            resp.media = {"error": "Unauthorized"}
            return
        try:
            collection_id = UUID(vector_store_id)
        except ValueError:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "Invalid vector store ID"}
            return

        try:
            body = await req.get_media()
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
            # Old clients sent allow_managed. Only signed delegation can grant it.
            if body.keys() - {"query", "filters", "rewrite_query", "ranking_options", "max_num_results", "allow_managed"}:
                raise ValueError("unsupported Vector Store parameter")
            if body.get("rewrite_query") is not None and body["rewrite_query"] is not False:
                raise ValueError("query rewriting is not supported")
            query = body.get("query")
            # LiteLLM forwards omitted optional parameters as JSON null.
            count = body.get("max_num_results")
            if count is None:
                count = 10
            ranking = body.get("ranking_options")
            if ranking is not None and not isinstance(ranking, dict):
                raise ValueError("ranking_options must be an object")
            if ranking and (ranking.keys() - {"ranker", "relrag"} or ranking.get("ranker", "auto") != "auto"):
                raise ValueError("unsupported ranking option")
            options = (ranking or {}).get("relrag", {})
            if not isinstance(options, dict) or options.keys() - {
                "retrieval_mode",
                "use_query_instruction",
                "ef_search",
                "trigram_rerank_limit",
                "trace_search",
                "benchmark_embedding",
            }:
                raise ValueError("invalid ranking_options.relrag")
            mode, instruction, ef_search, trace_search = parse_retrieval_options(options)
            filters, requested_knowledge_id = parse_search_filters(
                _native_filters(body.get("filters"))
            )
            benchmark = parse_benchmark_embedding(options, user, requested_knowledge_id)
            if not isinstance(query, str) or not query.strip():
                raise ValueError("query must be a non-empty string")
            if type(count) is not int or not 1 <= count <= 100:
                raise ValueError("max_num_results must be between 1 and 100")
        except (falcon.MediaMalformedError, falcon.MediaNotFoundError):
            resp.status = falcon.HTTP_400
            resp.media = {"error": "Invalid request body"}
            return
        except ValueError as exc:
            resp.status = falcon.HTTP_400
            resp.media = {"error": str(exc)}
            return

        if self._knowledge:
            page = await self._knowledge.search(req, collection_id, body, filters, count, vector=True)
            if page is not None:
                resp.media = page
                return
        try:
            results = await self._hybrid_search.execute(
                user.user_id,
                HybridSearchInput(
                    collection_id=collection_id,
                    query=query,
                    limit=count,
                    filters=filters,
                    allow_managed=authorize_managed_search(user, filters, requested_knowledge_id),
                    retrieval_mode=mode,
                    use_query_instruction=instruction,
                    ef_search=ef_search,
                    trace_search=trace_search,
                    benchmark_embedding=benchmark,
                ),
            )
        except InvalidBenchmarkEmbedding:
            resp.status = falcon.HTTP_400
            resp.media = {"error": "Invalid or expired benchmark embedding"}
            return
        except PermissionDenied:
            raise forbidden() from None

        resp.media = {
            "object": "vector_store.search_results.page",
            "search_query": query,
            "data": [
                {
                    "file_id": str(result.document_id),
                    "filename": result.metadata.get("source_file_name")
                    or result.document_title
                    or str(result.document_id),
                    "score": round(result.score, 6),
                    "content": [{"type": "text", "text": result.content}],
                    "attributes": {
                        "document_id": str(result.document_id),
                        "chunk_id": str(result.chunk_id),
                        "pack_id": str(result.pack_id),
                        **result.metadata,
                        **(
                            {"knowledge_id": requested_knowledge_id}
                            if isinstance(requested_knowledge_id, str)
                            else {}
                        ),
                        **({"location": result.location} if result.location is not None else {}),
                    },
                }
                for result in results
            ],
            "has_more": False,
            "next_page": None,
        }
        resp.status = falcon.HTTP_200
