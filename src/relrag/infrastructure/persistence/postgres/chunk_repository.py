"""PostgreSQL chunk repository implementation."""

import json
import re
from collections import defaultdict
from typing import Any, cast
from uuid import UUID

from pgvector import Vector
from psycopg import AsyncConnection, sql

from relrag.application.ports.repositories.chunk_repository import ChunkIdentity, SearchRow
from relrag.application.search_timing import SearchTiming
from relrag.application.use_cases.embedding_validation import (
    HALFVEC_HNSW_DIMENSIONS,
    SUPPORTED_HNSW_DIMENSIONS,
)
from relrag.config import get_settings
from relrag.domain.entities import Chunk
from relrag.domain.exceptions import EmbeddingSpaceMismatch
from relrag.infrastructure.persistence.postgres.managed_files import (
    MANAGED_FILE,
    unmanaged_document,
)


def _knowledge_terms(query: str) -> tuple[list[str], list[str]]:
    """Rank exact quoted passages and identifiers within the selected knowledge base."""
    quotes = re.findall(r'["\u00ab\u201c]([^"\u00bb\u201d]{5,160})["\u00bb\u201d]', query)
    phrases = sorted(
        dict.fromkeys(s.strip() for s in quotes if len(s.split()) >= 2), key=len, reverse=True
    )[:8]
    codes = dict.fromkeys(
        word for word in re.findall(r"\w+(?:-\w+)*", query)
        if (len(word) >= 4 and any(ch.isdigit() for ch in word)
            and (any(ch.isalpha() for ch in word) or word.isdecimal()))
        or (len(word) >= 3 and "-" in word and word.isupper())
    )
    return phrases, phrases + list(codes)[:6]


def _scope_ids(spec: object) -> list[str]:
    if isinstance(spec, dict) and spec.keys() == {"one_of"}:
        values = spec["one_of"]
    elif isinstance(spec, dict) and spec.keys() == {"eq"}:
        values = [spec["eq"]]
    else:
        values = [spec]
    if not isinstance(values, list) or not values or not all(
        isinstance(value, str) and value.strip() for value in values
    ):
        raise ValueError("Expected non-empty knowledge or file IDs")
    return values


def _file_scope(filters: dict[str, object]) -> tuple[list[str], list[str]]:
    # Without a KB, external_ref_id remains an ordinary document property.
    if "knowledge_id" not in filters:
        return [], []
    knowledge = _scope_ids(filters["knowledge_id"])
    refs = _scope_ids(filters["external_ref_id"]) if "external_ref_id" in filters else []
    return knowledge, refs


def _build_property_filter_conditions(
    property_filters: dict[str, object],
    collection_ids: list[UUID] | None = None,
) -> tuple[list[str], list[object]]:
    """Build SQL AND conditions and params for property filters."""
    conditions: list[str] = []
    params: list[object] = []
    # Each EXISTS has its own alias scope. Keys and values stay bound parameters.
    property_exists = sql.SQL(
        "EXISTS (SELECT 1 FROM property pr WHERE pr.document_id = p.document_id "
        "AND pr.key = %s AND {})"
    )
    knowledge_ids, refs = _file_scope(property_filters)
    if knowledge_ids:
        # A document may back several uploads. The membership and reference must
        # be true of ONE active logical_file, before any channel applies LIMIT.
        restrict_upload = sql.SQL(
            "AND lf.external_ref_id = ANY(%s) "
            "AND EXISTS (SELECT 1 FROM pack_collection link "
            "WHERE link.pack_id = p.id AND link.collection_id = lf.collection_id)"
        )
        active_file = sql.SQL(
            "EXISTS (SELECT 1 FROM logical_file lf "
            "WHERE lf.document_id = p.document_id "
            "AND lf.collection_id = ANY(%s) AND lf.state = 'ready' "
            "AND lf.deleted_at IS NULL "
            "AND NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone t "
            "WHERE t.external_ref_id = lf.external_ref_id AND t.domain = lf.domain "
            "AND t.collection_id = lf.collection_id) "
            # A bare JSON disjunction underestimates large KBs. With (pack_id, position)
            # available it can turn both GIN and ANN lookups into per-pack scans.
            # Missing membership stays false, including when only one field exists.
            "AND COALESCE((lf.metadata->'OpenWebUI-Knowledge-Ids' ?| %s "
            "OR lf.metadata->>'OpenWebUI-Knowledge-Id' = ANY(%s)), false) {})"
        )
        conditions.append(active_file.format(restrict_upload if refs else sql.SQL("")).as_string())
        params.extend([collection_ids, knowledge_ids, knowledge_ids])
        if refs:
            params.append(refs)
    for key, spec in property_filters.items():
        if knowledge_ids and key in ("knowledge_id", "external_ref_id"):
            continue
        if spec is None:
            continue
        if isinstance(spec, (bool, int, float, str)):
            spec = {"eq": spec}
        if not isinstance(spec, dict):
            continue
        if "one_of" in spec:
            vals = spec["one_of"]
            if isinstance(vals, list) and vals:
                conditions.append(
                    property_exists.format(sql.SQL("pr.value = ANY(%s)")).as_string()
                )
                params.extend([key, vals])
        elif "gte" in spec or "lte" in spec:
            gte, lte = spec.get("gte"), spec.get("lte")
            try:
                if gte is not None:
                    float(gte)
                if lte is not None:
                    float(lte)
                column = sql.SQL("pr.value::numeric")
            except (TypeError, ValueError):
                column = sql.SQL("pr.value::date")
            if gte is None and lte is None:
                continue
            bounds = []
            params.append(key)
            if gte is not None:
                bounds.append(sql.SQL("{} >= %s").format(column))
                params.append(gte)
            if lte is not None:
                bounds.append(sql.SQL("{} <= %s").format(column))
                params.append(lte)
            conditions.append(property_exists.format(sql.SQL(" AND ").join(bounds)).as_string())
        elif "eq" in spec:
            value = spec["eq"]
            str_value = "true" if value is True else "false" if value is False else str(value)
            conditions.append(property_exists.format(sql.SQL("pr.value = %s")).as_string())
            params.extend([key, str_value])
    return conditions, params


class PostgresChunkRepository:
    """Chunk repository with independently ranked vector, FTS and trigram candidates."""

    _TEXT_CONFIGS = {"simple", "russian", "english"}

    def __init__(self, conn: AsyncConnection) -> None:
        self._conn = conn

    async def create_batch(self, chunks: list[Chunk]) -> list[Chunk]:
        """Stream rows to psycopg in the caller's publication transaction."""
        if not chunks:
            return chunks
        # Both normal ingestion and migration populate a new or emptied pack.
        # Relabelling a partially populated pack would hide mixed revisions.
        packs = list({chunk.pack_id for chunk in chunks})
        updated = await self._conn.execute(
            "UPDATE pack p SET embedding_space=%s WHERE p.id=ANY(%s) "
            "AND NOT EXISTS (SELECT 1 FROM chunk c WHERE c.pack_id=p.id)",
            (get_settings().embedding_space, packs),
        )
        if updated.rowcount != len(packs):
            raise EmbeddingSpaceMismatch()

        # The unit of work registers pgvector. A plain list binds as a PostgreSQL
        # array and serializes every coordinate individually, even with executemany.
        rows = (
            (
                chunk.id,
                chunk.pack_id,
                chunk.content,
                Vector(chunk.embedding),
                chunk.position,
                json.dumps(chunk.source_location) if chunk.source_location is not None else None,
            )
            for chunk in chunks
        )
        async with self._conn.cursor() as cursor:
            await cursor.executemany(
                "INSERT INTO chunk (id, pack_id, content, embedding, position, source_location) "
                "VALUES (%s, %s, %s, %s, %s, %s::jsonb)",
                rows,
            )
        return chunks

    async def delete_by_pack_id(self, pack_id: UUID) -> list[ChunkIdentity]:
        """Delete the pack's chunks and return their identities without loading vectors."""
        cursor = await self._conn.execute(
            "DELETE FROM chunk WHERE pack_id = %s RETURNING id, position, content, source_location",
            (pack_id,),
        )
        return [ChunkIdentity(*row) for row in await cursor.fetchall()]

    async def get_by_pack_id(self, pack_id: UUID) -> list[Chunk]:
        """Get chunks for a pack."""
        cursor = await self._conn.execute(
            "SELECT id, pack_id, content, embedding, position, source_location "
            "FROM chunk WHERE pack_id = %s ORDER BY position",
            (pack_id,),
        )
        return [
            Chunk(
                id=row[0],
                pack_id=row[1],
                content=row[2],
                embedding=row[3],
                position=row[4],
                source_location=row[5],
            )
            for row in await cursor.fetchall()
        ]

    async def search(
        self,
        query_embedding: list[float],
        collection_id: UUID | None = None,
        query_fts: str | None = None,
        vector_weight: float = 0.6,
        fts_weight: float = 0.25,
        trigram_weight: float = 0.15,
        limit: int = 10,
        candidate_limit: int = 100,
        fusion: str = "rrf",
        retrieval_mode: str = "hybrid",
        rrf_k: int = 60,
        trigram_threshold: float = 0.6,
        trigram_mode: str = "word_similarity",
        property_filters: dict[str, object] | None = None,
        collection_ids: list[UUID] | None = None,
        ef_search: int | None = None,
        timing: SearchTiming | None = None,
        allow_managed: bool = False,
    ) -> list[SearchRow]:
        """Fuse independent candidate lists for one or more authorized Search Indexes.

        ``collection_ids`` is an internal, permission-resolved scope supplied by
        the use case, never copied from a request body. FTS uses a separate query
        for each configured text-search language; the allowlisted config is
        embedded as a SQL literal so PostgreSQL can match its GIN expression index.
        """
        if fusion not in {"rrf", "weighted"}:
            raise ValueError("fusion must be 'rrf' or 'weighted'")
        if retrieval_mode not in {"hybrid", "vector", "fts", "trigram"}:
            raise ValueError("retrieval_mode must be hybrid, vector, fts, or trigram")
        if trigram_mode not in {"similarity", "word_similarity"}:
            raise ValueError("trigram_mode must be similarity or word_similarity")

        scope_ids = list(dict.fromkeys(collection_ids or ([collection_id] if collection_id else [])))
        if not scope_ids:
            return []
        knowledge_ids, refs = _file_scope(property_filters or {})
        where_extra: sql.Composable = sql.SQL("")
        filter_params: list[object] = []
        if property_filters:
            conditions, filter_params = _build_property_filter_conditions(property_filters, scope_ids)
            if conditions:
                where_extra = sql.SQL(" AND ") + sql.SQL(" AND ").join(map(sql.SQL, conditions))

        if not (allow_managed and knowledge_ids):
            # Filter before applying any channel's LIMIT, including the HNSW scan.
            # Properties of the first upload cannot authorize or identify a shared alias.
            alias = not any(
                key in {"knowledge_id", "external_ref_id", "source_file_name"} or key.startswith("s3_")
                for key in (property_filters or {})
            )
            where_extra += sql.SQL(" AND ") + sql.SQL(unmanaged_document(pack=True, allow_alias=alias))
            if alias:
                filter_params.append(scope_ids)

        if timing:
            timing.start("config")
        candidate_limit = min(max(candidate_limit, limit), 1000)
        query_text = query_fts.strip() if query_fts else ""
        configs_cursor = await self._conn.execute(
            "SELECT col.id, col.text_search_config, cfg.embedding_dimensions "
            "FROM collection col JOIN configuration cfg ON cfg.id = col.configuration_id "
            "WHERE col.id = ANY(%s) AND col.deleted_at IS NULL",
            (scope_ids,),
        )
        config_rows = await configs_cursor.fetchall()
        if not config_rows:
            return []
        config_groups: dict[str, list[UUID]] = defaultdict(list)
        config_dimensions: set[int] = set()
        for scoped_id, raw_config, dimensions in config_rows:
            text_config = str(raw_config)
            if text_config not in self._TEXT_CONFIGS:
                raise ValueError("Search Index has an unsupported text search configuration")
            config_groups[text_config].append(scoped_id)
            config_dimensions.add(int(dimensions))

        if retrieval_mode in {"hybrid", "vector"} and query_embedding:
            if len(config_dimensions) != 1:
                raise ValueError(
                    "Vector search scope must resolve to indexes with one shared embedding dimension"
                )
            embedding_dimensions = next(iter(config_dimensions))
            if embedding_dimensions not in SUPPORTED_HNSW_DIMENSIONS:
                raise ValueError(
                    "This prototype has HNSW indexes for dimensions 1024, 1536, and 2048; "
                    f"search index requests {embedding_dimensions}"
                )
            if len(query_embedding) != embedding_dimensions:
                raise ValueError(
                    "Query embedding dimension mismatch: "
                    f"search indexes require {embedding_dimensions}, got {len(query_embedding)}"
                )

        channel_rows: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        channel_groups_by_chunk: dict[UUID, dict[str, str]] = defaultdict(dict)
        from_sql = sql.SQL("""
            FROM chunk c
            JOIN pack p ON p.id = c.pack_id
            JOIN document d ON d.id = p.document_id
        """)
        base_where = sql.SQL("""WHERE p.deleted_at IS NULL AND d.deleted_at IS NULL
            AND EXISTS (
                SELECT 1 FROM pack_collection pc
                WHERE pc.pack_id = p.id AND pc.collection_id = ANY(%s)
            )""")
        doc_props_sql = sql.SQL("""
            LEFT JOIN LATERAL (
                SELECT json_object_agg(key, value) AS doc_props
                FROM property WHERE document_id = p.document_id
            ) props ON true
        """)
        search_parts = {
            "from_sql": from_sql,
            "base_where": base_where,
            "doc_props_sql": doc_props_sql,
            "where_extra": where_extra,
        }

        # HNSW visits the shared graph before testing membership. For a small
        # KB, a bounded pack-index scan can score every permitted chunk instead.
        # This probe is a cost hint only. Each ranking statement resolves all
        # permissions again in its own snapshot, without a pack or chunk cap.
        small_scope = False
        eligible = sql.SQL("""
            SELECT p.id, p.document_id FROM pack p
            JOIN document d ON d.id = p.document_id
            {base_where} {where_extra}
        """).format(base_where=base_where, where_extra=where_extra)
        if knowledge_ids and retrieval_mode != "fts":
            probe = await self._conn.execute(
                sql.SQL("""
                WITH sample AS MATERIALIZED ({eligible} LIMIT 257)
                SELECT CASE WHEN (SELECT count(*) FROM sample) > 256 THEN false
                       ELSE NOT EXISTS (
                           SELECT 1 FROM sample s CROSS JOIN LATERAL (
                               SELECT 1 FROM chunk c WHERE c.pack_id = s.id OFFSET 0
                           ) part OFFSET 16000
                       ) END AS small_scope
                """).format(eligible=eligible).as_string(),
                [scope_ids, *filter_params],
            )
            size_row = await probe.fetchone()
            small_scope = bool(size_row and size_row[0] is True)
            if small_scope:
                # The planner cannot see the measured bound. Compiling these
                # joins costs more than the small scan. Reset at transaction end.
                await self._conn.execute("SET LOCAL jit = off")

        # OFFSET 0 keeps the indexed, parameterized pack lookup below the
        # similarity predicate. Fetch properties only for the winning rows.
        scoped_rank = sql.SQL("""
            {guard}
            WITH eligible_packs AS MATERIALIZED ({eligible})
            SELECT p.id, p.pack_id, p.document_id, p.content, p.channel_score,
                   props.doc_props, p.source_location
            FROM (
                SELECT c.id, c.pack_id, eligible.document_id, c.content,
                       {score} AS channel_score, c.source_location
                FROM eligible_packs eligible CROSS JOIN LATERAL (
                    SELECT id, pack_id, content, embedding, source_location
                    FROM chunk c WHERE c.pack_id = eligible.id OFFSET 0
                ) c
                WHERE {condition}
                ORDER BY channel_score DESC, c.id
                LIMIT %s
            ) p
            {doc_props_sql}
            ORDER BY p.channel_score DESC, p.id
            {end}
        """)

        applied_ef_search = None
        if retrieval_mode in {"hybrid", "vector"} and query_embedding:
            if timing:
                timing.start("vector")
            # HNSW applies collection filtering after the ANN traversal. Even a
            # singleton allowlist can be selective when other indexes share
            # this table, so keep scanning until the scoped candidate pool fills.
            await self._conn.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")
            embedding_dimensions = next(iter(config_dimensions))
            use_halfvec = not refs and embedding_dimensions in HALFVEC_HNSW_DIMENSIONS
            ann_candidate_limit = min(candidate_limit * 4, 1000) if use_halfvec else candidate_limit
            if ef_search is None:
                # Automatic breadth preserves a wider DBA setting.
                setting = await self._conn.execute(
                    "SELECT set_config('hnsw.ef_search', "
                    "greatest(current_setting('hnsw.ef_search', true)::int, %s::int)::text, true)",
                    (str(max(40, ann_candidate_limit)),),
                )
            else:
                # Use exactly the requested breadth for this transaction only.
                setting = await self._conn.execute(
                    "SELECT set_config('hnsw.ef_search', %s, true)::int", (str(ef_search),)
                )
            if ef_search is not None or timing:
                # Confirm auto breadth for probes without changing ordinary responses.
                confirmed = await setting.fetchone()
                if confirmed is None or (ef_search is not None and int(confirmed[0]) != ef_search):
                    raise RuntimeError("PostgreSQL did not apply the requested ef_search")
                applied_ef_search = int(confirmed[0])
            # Check exactly the same authorized scope in the candidate statement's
            # snapshot. A single NULL row means an incompatible pack. A valid
            # empty search returns zero rows. Do not fall back to lexical ranks.
            profile = get_settings()
            check_sql = sql.SQL("""
                WITH compatible AS MATERIALIZED (
                    SELECT NOT EXISTS (
                        SELECT 1 FROM pack p
                        JOIN document d ON d.id=p.document_id
                        JOIN pack_collection link ON link.pack_id=p.id
                        JOIN collection col ON col.id=link.collection_id
                        JOIN configuration cfg ON cfg.id=col.configuration_id
                        WHERE link.collection_id=ANY(%s)
                          AND p.deleted_at IS NULL AND d.deleted_at IS NULL
                          AND p.embedding_space IS DISTINCT FROM %s
                          AND (p.embedding_space IS NOT NULL OR NOT %s OR cfg.embedding_model<>%s)
                          {where_extra}
                    ) AS ok
                )
                SELECT hits.* FROM compatible guard LEFT JOIN LATERAL (
            """).format(where_extra=where_extra)
            check_params = [
                scope_ids, profile.embedding_space, profile.accept_legacy_embeddings,
                profile.embedding_model, *filter_params,
            ]
            vector_parts = {
                **search_parts,
                "check_sql": check_sql,
                "check_end": sql.SQL(") hits ON true WHERE NOT guard.ok OR hits.id IS NOT NULL"),
                "embedding_dimensions": sql.Literal(embedding_dimensions),
            }
            if knowledge_ids and not small_scope and embedding_dimensions == 1024:
                # Preserve ordered HNSW scans across inherited segments. A hash join
                # on pack would drain every index before sorting. This inner limit
                # is on the unique pack PK only; the candidate limit follows all ACLs.
                vector_parts["from_sql"] = sql.SQL("""
                    FROM chunk c
                    JOIN LATERAL (
                        SELECT id, document_id, deleted_at FROM pack WHERE id = c.pack_id LIMIT 1
                    ) p ON true
                    JOIN document d ON d.id = p.document_id
                """)
            if small_scope:
                dimension = vector_parts["embedding_dimensions"]
                cursor = await self._conn.execute(
                    scoped_rank.format(
                        guard=check_sql, end=vector_parts["check_end"],
                        eligible=eligible, doc_props_sql=doc_props_sql,
                        score=sql.SQL("1 - (c.embedding::vector({0}) <=> %s::vector({0}))").format(dimension),
                        condition=sql.SQL("guard.ok AND vector_dims(c.embedding) = {}").format(dimension),
                    ).as_string(),
                    [*check_params, scope_ids, *filter_params, query_embedding, candidate_limit],
                )
            elif use_halfvec:
                # pgvector HNSW supports up to 2,000 dimensions for vector and
                # 4,000 for halfvec. Use half precision only for ANN candidate
                # generation, then rerank those candidates with stored float32
                # vectors so the returned channel score keeps full precision.
                cursor = await self._conn.execute(
                    sql.SQL("""
                    {check_sql}
                    WITH vector_candidates AS MATERIALIZED (
                        SELECT c.id, c.pack_id, p.document_id, c.content,
                               c.embedding, props.doc_props, c.source_location
                        {from_sql}
                        {doc_props_sql}
                        {base_where} AND guard.ok AND vector_dims(c.embedding) = {embedding_dimensions}{where_extra}
                        ORDER BY c.embedding::halfvec({embedding_dimensions})
                            <=> %s::halfvec({embedding_dimensions})
                        LIMIT %s
                    )
                    SELECT id, pack_id, document_id, content,
                           (1 - (embedding::vector({embedding_dimensions})
                                <=> %s::vector({embedding_dimensions}))) AS channel_score,
                           doc_props, source_location
                    FROM vector_candidates
                    ORDER BY embedding::vector({embedding_dimensions})
                        <=> %s::vector({embedding_dimensions})
                    LIMIT %s
                    {check_end}
                    """).format(**vector_parts).as_string(),
                    [
                        *check_params, scope_ids,
                        *filter_params,
                        query_embedding,
                        ann_candidate_limit,
                        query_embedding,
                        query_embedding,
                        candidate_limit,
                    ],
                )
            else:
                # For a selected upload, score its chunks exactly. A bounded
                # global HNSW traversal can exhaust its budget outside this file.
                order: sql.Composable = sql.SQL("channel_score DESC, c.id")
                order_params = []
                if not refs:
                    order = sql.SQL("c.embedding::vector({0}) <=> %s::vector({0})").format(
                        sql.Literal(embedding_dimensions)
                    )
                    order_params.append(query_embedding)
                cursor = await self._conn.execute(
                    sql.SQL("""
                    {check_sql}
                    SELECT c.id, c.pack_id, p.document_id, c.content,
                           (1 - (c.embedding::vector({embedding_dimensions}) <=> %s::vector({embedding_dimensions}))) AS channel_score,
                           props.doc_props, c.source_location
                    {from_sql}
                    {doc_props_sql}
                    {base_where} AND guard.ok AND vector_dims(c.embedding) = {embedding_dimensions}{where_extra}
                    ORDER BY {order}
                    LIMIT %s
                    {check_end}
                    """).format(**vector_parts, order=order).as_string(),
                    [*check_params, query_embedding, scope_ids, *filter_params, *order_params, candidate_limit],
                )
            channel_rows["vector"] = await cursor.fetchall()
            if channel_rows["vector"] and channel_rows["vector"][0][0] is None:
                raise EmbeddingSpaceMismatch()

        # A natural-language question rarely matches a whole-row plainto_tsquery.
        # Keep identifiers (trial accessions, archive codes) as independent candidates,
        # under the same permissions, KB and version filters as the vector channel.
        phrases: list[str] = []
        identifiers: list[str] = []
        if retrieval_mode in {"hybrid", "fts"} and query_text:
            if timing:
                timing.start("fts")
            if retrieval_mode == "hybrid" and (property_filters or {}).get("knowledge_id"):
                phrases, identifiers = _knowledge_terms(query_text)
            fts_rank_scores: dict[UUID, float] = defaultdict(float)
            fts_rows_by_id: dict[UUID, tuple[Any, ...]] = {}
            for text_config, configured_ids in config_groups.items():
                terms = identifiers or [query_text]
                config = sql.Literal(text_config)
                term = sql.SQL("plainto_tsquery({}, %s)").format(config)
                tsquery = sql.SQL(" || ").join([term] * len(terms))
                cursor = await self._conn.execute(
                    sql.SQL("""
                    SELECT c.id, c.pack_id, p.document_id, c.content,
                           ts_rank_cd(to_tsvector({text_config}, c.content),
                                      ({tsquery})) AS channel_score,
                           props.doc_props, c.source_location
                    {from_sql}
                    {doc_props_sql}
                    {base_where} AND to_tsvector({text_config}, c.content)
                        @@ ({tsquery})
                    {where_extra}
                    ORDER BY channel_score DESC
                    LIMIT %s
                    """).format(**search_parts, text_config=config, tsquery=tsquery).as_string(),
                    [*terms, configured_ids, *terms, *filter_params, candidate_limit],
                )
                fts_rows = await cursor.fetchall()
                if len(config_groups) == 1:
                    channel_rows["fts"] = fts_rows
                    for row in fts_rows:
                        channel_groups_by_chunk[row[0]]["fts"] = text_config
                else:
                    for rank, row in enumerate(fts_rows, start=1):
                        fts_rows_by_id.setdefault(row[0], row)
                        fts_rank_scores[row[0]] += 1 / (rrf_k + rank)
            if len(config_groups) > 1:
                ordered_ids = sorted(fts_rank_scores, key=fts_rank_scores.__getitem__, reverse=True)[:candidate_limit]
                channel_rows["fts"] = [
                    (
                        *fts_rows_by_id[chunk_id][:4],
                        fts_rank_scores[chunk_id],
                        fts_rows_by_id[chunk_id][5],
                        fts_rows_by_id[chunk_id][6],
                    )
                    for chunk_id in ordered_ids
                ]
                for chunk_id in ordered_ids:
                    channel_groups_by_chunk[chunk_id]["fts"] = "__fts_config_rrf__"

        if retrieval_mode in {"hybrid", "trigram"} and len(query_text) >= 3:
            if timing:
                timing.start("trigram")
            if trigram_mode == "word_similarity":
                threshold_setting = "pg_trgm.word_similarity_threshold"
                score_expression = sql.SQL("word_similarity(%s, c.content)")
                match_expression = sql.SQL("c.content %%> %s")
                order_expression = sql.SQL("word_similarity(%s, c.content) DESC")
            else:
                threshold_setting = "pg_trgm.similarity_threshold"
                score_expression = sql.SQL("similarity(c.content, %s)")
                match_expression = sql.SQL("c.content %% %s")
                order_expression = sql.SQL("c.content <-> %s")
            await self._conn.execute(
                "SELECT set_config(%s, %s, true)",
                (threshold_setting, str(trigram_threshold)),
            )
            if small_scope:
                cursor = await self._conn.execute(
                    scoped_rank.format(
                        guard=sql.SQL(""), end=sql.SQL(""),
                        eligible=eligible, doc_props_sql=doc_props_sql,
                        score=score_expression, condition=match_expression,
                    ).as_string(),
                    [scope_ids, *filter_params, query_text, query_text, candidate_limit],
                )
            else:
                cursor = await self._conn.execute(
                    sql.SQL("""
                    SELECT c.id, c.pack_id, p.document_id, c.content,
                           {score_expression} AS channel_score,
                           props.doc_props, c.source_location
                    {from_sql}
                    {doc_props_sql}
                    {base_where} AND {match_expression}
                    {where_extra}
                    ORDER BY {order_expression}
                    LIMIT %s
                    """).format(
                        **search_parts,
                        score_expression=score_expression,
                        match_expression=match_expression,
                        order_expression=order_expression,
                    ).as_string(),
                    [query_text, scope_ids, query_text, *filter_params, query_text, candidate_limit],
                )
            channel_rows["trigram"] = await cursor.fetchall()

        if timing:
            timing.start("fusion")
        weights = {
            "vector": max(0.0, vector_weight),
            "fts": max(0.0, fts_weight),
            "trigram": max(0.0, trigram_weight),
        }
        active_channels = [name for name, rows in channel_rows.items() if rows and weights[name] > 0]
        if retrieval_mode != "hybrid":
            active_channels = [retrieval_mode] if channel_rows.get(retrieval_mode) else []
            weights = {name: float(name == retrieval_mode) for name in weights}
        weight_total = sum(weights[name] for name in active_channels)
        if not active_channels or weight_total == 0:
            return []

        fused: dict[UUID, dict[str, Any]] = {}
        for channel in active_channels:
            rows = channel_rows[channel]
            # Reindexing can reorder equal scores. RRF assigns a different
            # weight to each position, so stabilize its candidate lists without
            # changing single-channel ranking or the single-key HNSW ordering.
            if retrieval_mode == "hybrid" and fusion == "rrf":
                rows.sort(key=lambda row: (-row[4], row[0]))
            values = [float(row[4]) for row in rows]
            low, high = min(values), max(values)
            for rank, row in enumerate(rows, start=1):
                chunk_id = row[0]
                result = fused.setdefault(
                    chunk_id,
                    {
                        "chunk_id": row[0],
                        "pack_id": row[1],
                        "document_id": row[2],
                        "content": row[3],
                        "doc_props": row[5],
                        "source_location": row[6],
                        "vector_score": 0.0,
                        "fts_score": 0.0,
                        "trigram_score": 0.0,
                        "_ranks": {},
                        "_normalized": {},
                    },
                )
                raw_score = float(row[4])
                result[f"{channel}_score"] = raw_score
                result["_ranks"][channel] = rank
                result["_normalized"][channel] = (
                    (raw_score - low) / (high - low) if high > low else 1.0
                )

        for result in fused.values():
            if applied_ef_search is not None:
                result["ef_search"] = applied_ef_search
            if fusion == "rrf":
                result["score"] = sum(
                    weights[channel] / (rrf_k + result["_ranks"][channel])
                    for channel in active_channels
                    if channel in result["_ranks"]
                ) / weight_total
            else:
                result["score"] = sum(
                    weights[channel] * result["_normalized"].get(channel, 0.0)
                    for channel in active_channels
                ) / weight_total
            result["_channel_ranks"] = dict(result.get("_ranks", {}))
            result["_channel_groups"] = channel_groups_by_chunk.get(result["chunk_id"], {})
            result.pop("_ranks", None)
            result.pop("_normalized", None)

        if identifiers:
            for result in fused.values():
                content = result["content"].casefold()
                matches = sum(t.casefold() in content for t in identifiers)
                if matches:
                    sheet = (result["source_location"] or {}).get("sheet", "")
                    exact_sheet = bool(sheet and sheet.casefold() in query_text.casefold())
                    matches += sum(t.casefold() in content for t in phrases)
                    bonus = min(4, matches + 2 * int(exact_sheet))
                    result["score"] += bonus * (1 / (rrf_k + 1) if fusion == "rrf" else 0.1)
                    if fusion == "weighted":
                        result["score"] = min(1.0, result["score"])
        results = sorted(fused.values(), key=lambda item: item["score"], reverse=True)[:limit]
        if timing:
            timing.start("metadata")
        # Identical bytes can be uploaded under different names. Resolve the name and
        # reference together in the authorized scope, never from the first upload.
        document_ids = {
            result["document_id"]
            for result in results
            if knowledge_ids or {"external_ref_id", "s3_domain"} & (result.get("doc_props") or {}).keys()
        }
        if document_ids:
            cursor = await self._conn.execute(
                sql.SQL("""
                SELECT DISTINCT ON (document_id) document_id, external_ref_id, display_name
                FROM logical_file lf
                WHERE document_id = ANY(%s) AND collection_id = ANY(%s) AND state = 'ready'
                  AND lf.deleted_at IS NULL
                  AND NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone t
                      WHERE t.external_ref_id = lf.external_ref_id AND t.domain = lf.domain
                        AND t.collection_id = lf.collection_id)
                  AND {visibility}
                  AND (%s OR lf.external_ref_id = ANY(%s))
                ORDER BY document_id, updated_at DESC, id
                """).format(visibility=sql.SQL(
                    "(metadata->'OpenWebUI-Knowledge-Ids' ?| %s OR metadata->>'OpenWebUI-Knowledge-Id' = ANY(%s))"
                    if knowledge_ids else f"NOT COALESCE(({MANAGED_FILE}), false)"
                )).as_string(),
                (list(document_ids), scope_ids, *([knowledge_ids, knowledge_ids] if knowledge_ids else []),
                 not refs, refs),
            )
            source_refs = {doc: (ref, name) for doc, ref, name in await cursor.fetchall()}
            if knowledge_ids:
                # A membership may have disappeared after ranking.
                results = [hit for hit in results if hit["document_id"] in source_refs]
            for result in results:
                if result["document_id"] in document_ids:
                    ref, name = source_refs.get(result["document_id"], (None, None))
                    result["doc_props"] = {
                        **{k: v for k, v in (result.get("doc_props") or {}).items()
                           if k not in {"s3_bucket", "s3_key", "s3_version_id"}},
                        "external_ref_id": ref,
                        "source_file_name": name,
                    }

        if timing:
            timing.start("other")
        return cast(list[SearchRow], results)
