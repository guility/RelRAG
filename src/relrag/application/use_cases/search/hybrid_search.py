"""Hybrid search use case - vector + full-text."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal
from uuid import UUID

from relrag.application.benchmark_embedding import BenchmarkEmbedding
from relrag.application.ports import EmbeddingProvider, PermissionChecker, UnitOfWorkFactory
from relrag.application.search_timing import SearchTiming
from relrag.application.use_cases.embedding_validation import validate_embedding_batch
from relrag.domain.exceptions import PermissionDenied


@dataclass
class HybridSearchResult:
    """Single search result."""

    chunk_id: UUID
    pack_id: UUID
    document_id: UUID
    content: str
    vector_score: float
    fts_score: float
    trigram_score: float
    score: float
    document_title: str | None
    metadata: dict[str, str | int]
    location: dict[str, object] | None = None


@dataclass
class HybridSearchInput:
    """Input for hybrid search."""

    collection_id: UUID
    query: str
    vector_weight: float = 0.6
    fts_weight: float = 0.25
    trigram_weight: float = 0.15
    limit: int = 10
    filters: dict[str, Any] | None = None  # key -> { gte?, lte?, one_of?, eq? }
    candidate_limit: int = 100
    fusion: str = "rrf"
    retrieval_mode: str = "hybrid"
    rrf_k: int = 60
    trigram_threshold: float = 0.6
    trigram_mode: Literal["similarity", "word_similarity"] = "word_similarity"
    use_query_instruction: bool = True
    ef_search: int | None = None
    trace_search: bool = False
    benchmark_embedding: BenchmarkEmbedding | None = None
    allow_managed: bool = False


class HybridSearchUseCase:
    """Hybrid search across vector, full-text and trigram candidate channels."""

    def __init__(
        self,
        unit_of_work_factory: UnitOfWorkFactory,
        permission_checker: PermissionChecker,
        embedding_provider: EmbeddingProvider,
        scope_strategy: Literal["per_index", "shared_table"] = "per_index",
        *,
        query_prefix: str = "",
        benchmark_secret: str = "",
        embedding_space: str = "",
    ) -> None:
        self._uow_factory = unit_of_work_factory
        self._permission_checker = permission_checker
        self._embedding_provider = embedding_provider
        self._scope_strategy = scope_strategy
        self._query_prefix = query_prefix
        self._benchmark_secret = benchmark_secret
        self._embedding_space = embedding_space

    async def execute(
        self, user_id: str, input_data: HybridSearchInput
    ) -> list[HybridSearchResult]:
        """Execute hybrid search."""
        timing = SearchTiming() if input_data.trace_search else None
        search_collection_ids = await self._permission_checker.resolve_search_scope(
            user_id, input_data.collection_id
        )
        if not search_collection_ids:
            raise PermissionDenied("User does not have read access to collection")
        if input_data.allow_managed:
            if input_data.collection_id not in search_collection_ids:
                raise PermissionDenied("Managed read outside the requested collection")
            search_collection_ids = [input_data.collection_id]

        embedding: list[float] = []
        benchmark = input_data.benchmark_embedding
        cipher = None
        if input_data.retrieval_mode in {"hybrid", "vector"}:
            if timing:
                timing.start("config")
            async with self._uow_factory() as uow:
                configs = [
                    await uow.configurations.get_by_collection_id(collection_id)
                    for collection_id in search_collection_ids
                ]
            dimensions = {
                config.embedding_dimensions for config in configs if config is not None
            }
            if len(dimensions) != 1 or len(configs) != len(search_collection_ids):
                raise ValueError(
                    "Vector search scope must resolve to indexes with one shared embedding dimension"
                )
            dimension = dimensions.pop()
            prefix = self._query_prefix if input_data.use_query_instruction else ""
            if benchmark:
                indexes = sorted(
                    (str(cid), str(cfg.id), cfg.embedding_model, cfg.embedding_dimensions)
                    for cid, cfg in zip(search_collection_ids, configs, strict=True) if cfg
                )
                cipher = benchmark.cipher(
                    self._benchmark_secret, user_id, str(input_data.collection_id), indexes,
                    self._embedding_space, input_data.query, input_data.use_query_instruction, prefix,
                )
            if benchmark and cipher and benchmark.token != "prepare":
                if timing:
                    timing.start("other")
                query_embedding = [benchmark.restore(cipher, dimension)]
            else:
                if timing:
                    timing.start("embedding")
                query_embedding = await self._embedding_provider.embed([prefix + input_data.query])
            validate_embedding_batch(
                query_embedding,
                expected_count=1,
                expected_dimensions=dimension,
            )
            embedding = query_embedding[0] if query_embedding else []

        if timing:
            timing.start("other")
        async with self._uow_factory() as uow:
            search = partial(
                uow.chunks.search,
                query_embedding=embedding,
                query_fts=input_data.query,
                vector_weight=input_data.vector_weight,
                fts_weight=input_data.fts_weight,
                trigram_weight=input_data.trigram_weight,
                candidate_limit=input_data.candidate_limit,
                fusion=input_data.fusion,
                retrieval_mode=input_data.retrieval_mode,
                ef_search=input_data.ef_search,
                timing=timing,
                rrf_k=input_data.rrf_k,
                trigram_threshold=input_data.trigram_threshold,
                trigram_mode=input_data.trigram_mode,
                property_filters=input_data.filters,
                allow_managed=input_data.allow_managed,
            )
            results: Sequence[Mapping[str, Any]]
            if self._scope_strategy == "shared_table":
                results = await search(
                    collection_ids=search_collection_ids,
                    limit=input_data.limit,
                )
            else:
                per_index_results = []
                for collection_id in search_collection_ids:
                    per_index_results.append(
                        await search(
                            collection_id=collection_id,
                            limit=max(input_data.limit, input_data.candidate_limit),
                        )
                    )
                if timing:
                    timing.start("fusion")
                if len(per_index_results) == 1:
                    results = per_index_results[0][: input_data.limit]
                else:
                    results = self._merge_index_rankings(
                        per_index_results,
                        limit=input_data.limit,
                        fusion=input_data.fusion,
                        retrieval_mode=input_data.retrieval_mode,
                        vector_weight=input_data.vector_weight,
                        fts_weight=input_data.fts_weight,
                        trigram_weight=input_data.trigram_weight,
                        rrf_k=input_data.rrf_k,
                    )
            if timing:
                timing.start("metadata")

            def _doc_metadata(doc_props: dict[str, Any] | None) -> tuple[str | None, dict[str, str]]:
                if not doc_props or not isinstance(doc_props, dict):
                    return None, {}
                title = doc_props.get("title")
                if isinstance(title, list):
                    title = title[0] if title else None
                title_str = str(title).strip() if title else None
                meta: dict[str, str] = {}
                for key in (
                    "author",
                    "created_date",
                    "modified_date",
                    "page_count",
                    "file_size_mb",
                    "external_ref_id",
                    "source_file_name",
                ):
                    v = doc_props.get(key)
                    if v is not None and str(v).strip():
                        meta[key] = str(v).strip()
                return title_str or meta.get("source_file_name"), meta

            out: list[HybridSearchResult] = []
            for r in results:
                doc_title, meta = _doc_metadata(r.get("doc_props"))
                metadata = dict[str, str | int](meta)
                if "ef_search" in r:
                    metadata["ef_search"] = r["ef_search"]
                out.append(
                    HybridSearchResult(
                        chunk_id=r["chunk_id"],
                        pack_id=r["pack_id"],
                        document_id=r["document_id"],
                        content=r["content"],
                        vector_score=r["vector_score"],
                        fts_score=r["fts_score"],
                        trigram_score=r["trigram_score"],
                        score=r["score"],
                        document_title=doc_title,
                        metadata=metadata,
                        location=r.get("source_location"),
                    )
                )
            if timing:
                timing.start("other")
        if timing and out:
            if benchmark and cipher:
                if benchmark.token == "prepare":
                    out[0].metadata["relrag_benchmark_embedding"] = benchmark.prepare(cipher, embedding)
                else:
                    out[0].metadata["relrag_embedding_reused"] = 1
            out[0].metadata["relrag_trace_ms"] = timing.finish()
        return out

    @staticmethod
    def _merge_index_rankings(
        result_groups: Sequence[Sequence[Mapping[str, Any]]],
        *,
        limit: int,
        fusion: str = "rrf",
        retrieval_mode: str = "hybrid",
        vector_weight: float = 0.6,
        fts_weight: float = 0.25,
        trigram_weight: float = 0.15,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """Globally fuse channel candidates returned from separate indexes."""
        weights = {
            "vector": max(0.0, vector_weight),
            "fts": max(0.0, fts_weight),
            "trigram": max(0.0, trigram_weight),
        }
        if retrieval_mode != "hybrid":
            weights = {channel: float(channel == retrieval_mode) for channel in weights}

        merged: dict[UUID, dict[str, Any]] = {}
        for results in result_groups:
            for result in results:
                chunk_id = result["chunk_id"]
                if chunk_id not in merged:
                    merged[chunk_id] = {
                        **result,
                        "score": 0.0,
                        "_channel_candidates": {},
                    }
                candidate = merged[chunk_id]
                for channel, rank in result.get("_channel_ranks", {}).items():
                    if channel not in weights or weights[channel] <= 0:
                        continue
                    raw_score = float(result.get(f"{channel}_score", 0.0))
                    group = result.get("_channel_groups", {}).get(channel, channel)
                    channel_candidates = candidate["_channel_candidates"].setdefault(
                        channel, {}
                    )
                    existing = channel_candidates.get(group)
                    if existing is None or raw_score > existing["raw_score"]:
                        channel_candidates[group] = {
                            "raw_score": raw_score,
                            "local_rank": int(rank),
                        }
                    elif raw_score == existing["raw_score"]:
                        existing["local_rank"] = min(existing["local_rank"], int(rank))
                    candidate[f"{channel}_score"] = max(
                        float(candidate.get(f"{channel}_score", 0.0)), raw_score
                    )

        active_channels = [
            channel
            for channel, weight in weights.items()
            if weight > 0
            and any(channel in item["_channel_candidates"] for item in merged.values())
        ]
        weight_total = sum(weights[channel] for channel in active_channels)
        channel_rankings: dict[str, dict[UUID, int]] = {}
        channel_values: dict[str, dict[UUID, float]] = {}
        channel_ranges: dict[str, tuple[float, float]] = {}
        for channel in active_channels:
            by_group: dict[str, list[tuple[UUID, float, int]]] = defaultdict(list)
            for chunk_id, item in merged.items():
                for group, evidence in item["_channel_candidates"].get(channel, {}).items():
                    by_group[group].append(
                        (chunk_id, evidence["raw_score"], evidence["local_rank"])
                    )

            group_rrf_scores: dict[UUID, float] = defaultdict(float)
            group_raw_scores: dict[UUID, float] = {}
            group_rank_tiebreak: dict[UUID, int] = {}
            for group_items in by_group.values():
                group_items.sort(key=lambda row: (row[1], -row[2]), reverse=True)
                for rank, (chunk_id, raw_score, local_rank) in enumerate(group_items, 1):
                    group_rrf_scores[chunk_id] += 1 / (rrf_k + rank)
                    group_raw_scores[chunk_id] = max(
                        group_raw_scores.get(chunk_id, raw_score), raw_score
                    )
                    group_rank_tiebreak[chunk_id] = min(
                        group_rank_tiebreak.get(chunk_id, local_rank), local_rank
                    )

            if len(by_group) == 1:
                only_group = next(iter(by_group.values()))
                values = {chunk_id: score for chunk_id, score, _ in only_group}
            else:
                values = dict(group_rrf_scores)
            channel_values[channel] = values
            channel_items = sorted(
                values,
                key=lambda chunk_id: (
                    values[chunk_id],
                    group_raw_scores[chunk_id],
                    -group_rank_tiebreak[chunk_id],
                ),
                reverse=True,
            )
            channel_rankings[channel] = {
                chunk_id: rank
                for rank, chunk_id in enumerate(channel_items, 1)
            }
            scores = list(values.values())
            channel_ranges[channel] = (min(scores), max(scores))

        for chunk_id, item in merged.items():
            candidates = item.pop("_channel_candidates")
            if fusion == "rrf":
                item["score"] = sum(
                    weights[channel] / (rrf_k + channel_rankings[channel][chunk_id])
                    for channel in active_channels
                    if channel in channel_rankings and chunk_id in channel_rankings[channel]
                ) / weight_total if weight_total else 0.0
            else:
                score = 0.0
                for channel in active_channels:
                    if channel not in candidates or chunk_id not in channel_values[channel]:
                        continue
                    low, high = channel_ranges[channel]
                    raw_score = channel_values[channel][chunk_id]
                    normalized = (raw_score - low) / (high - low) if high > low else 1.0
                    score += weights[channel] * normalized
                item["score"] = score / weight_total if weight_total else 0.0
            item.pop("_channel_ranks", None)
            item.pop("_channel_groups", None)

        return sorted(merged.values(), key=lambda item: item["score"], reverse=True)[:limit]
