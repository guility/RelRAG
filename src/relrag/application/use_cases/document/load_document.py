"""Load document use case."""

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from uuid import UUID, uuid4

from relrag.application.dto.chunking_config import ChunkingConfig
from relrag.application.dto.document_dto import DocumentCreateInput, DocumentOutput
from relrag.application.index_timing import (
    IndexTiming,
    indexing_operation,
    measure,
    transaction_time,
)
from relrag.application.ports import (
    Chunker,
    EmbeddingProvider,
    PermissionChecker,
    UnitOfWork,
    UnitOfWorkFactory,
)
from relrag.application.ports.embedding_provider import EmbeddingCheckpoint
from relrag.application.ports.repositories.chunk_repository import ChunkIdentity
from relrag.application.use_cases.document.file_chunks import file_chunks
from relrag.application.use_cases.document.source_locations import anchored_chunks
from relrag.application.use_cases.embedding_validation import validate_embedding_batch
from relrag.domain.entities import Chunk, Configuration, Document, Pack, Property
from relrag.domain.exceptions import PermissionDenied
from relrag.domain.value_objects import PermissionAction, PropertyType

Finish = Callable[[], Awaitable[DocumentOutput]]
Prepare = Callable[[UnitOfWork], Awaitable[tuple[list[Chunk], Finish]]]
Publish = Callable[[Prepare], Awaitable[DocumentOutput]]


class SourceConflict(ValueError):
    """The original or its target changed during an indexing transaction."""


@dataclass(frozen=True)
class IndexSource:
    """Original identity checked again inside the publication transaction."""
    file_id: UUID
    version: str
    digest: bytes
    preview: bytes | None = None
    knowledge_id: str | None = None
    document_id: UUID | None = None
    reindex_claim: tuple[int, datetime] | None = None
    ingest_claim: tuple[int, datetime] | None = None
    checkpoint_scope: bytes | None = None
    ingest_attempt: str | None = None
    managed: bool = False
    bulk: bool = False


class LoadDocumentUseCase:
    """Load document into collection: deduplication, chunking, embedding, save."""

    def __init__(
        self,
        unit_of_work_factory: UnitOfWorkFactory,
        permission_checker: PermissionChecker,
        chunker: Chunker,
        embedding_provider: EmbeddingProvider,
        *,
        document_prefix: str = "",
        bulk_publish: Publish | None = None,
        checkpoint_factory: Callable[[IndexSource, UUID, str, Configuration], EmbeddingCheckpoint] | None = None,
    ) -> None:
        self._uow_factory = unit_of_work_factory
        self._permission_checker = permission_checker
        self._chunker = chunker
        self._embedding_provider = embedding_provider
        self._document_prefix = document_prefix
        self._checkpoint_factory = checkpoint_factory
        self._bulk_publish = bulk_publish

    async def require_write(self, user_id: str, collection_id: UUID) -> None:
        if not await self._permission_checker.check(user_id, collection_id, PermissionAction.WRITE):
            raise PermissionDenied("User does not have write access to collection")

    @staticmethod
    async def _target(
        uow: UnitOfWork, source_hash: bytes, collection_id: UUID | None, document_id: UUID | None
    ) -> tuple[Document | None, Pack | None]:
        if document_id is None:
            doc = await uow.documents.get_by_source_hash(source_hash)
        else:
            doc = await uow.documents.get_by_id(document_id)
            if not doc or doc.id != document_id or doc.source_hash != source_hash or doc.deleted_at:
                raise SourceConflict("The indexed document changed before reindexing")
        if not doc or doc.deleted_at:
            return None, None
        packs, _ = await uow.packs.list(document_id=doc.id, collection_id=collection_id, limit=1)
        return doc, packs[0] if packs else None

    @staticmethod
    async def _reuse(
        uow: UnitOfWork, collection_id: UUID, doc: Document, pack: Pack, source: IndexSource | None
    ) -> DocumentOutput:
        await uow.packs.add_to_collection(pack.id, collection_id)
        if source:
            await uow.publish_extraction(source, collection_id, doc.id)
        return DocumentOutput(
            id=doc.id, content=doc.content, source_hash=doc.source_hash,
            created_at=doc.created_at, updated_at=doc.updated_at, deleted_at=doc.deleted_at,
        )

    async def execute(self, user_id: str, input_data: DocumentCreateInput, *, reindex: bool = False, source: IndexSource | None = None) -> DocumentOutput:
        """Load document into collection."""
        with indexing_operation("direct") as timing:
            return await self._execute(user_id, input_data, reindex, source, timing)

    async def _execute(
        self, user_id: str, input_data: DocumentCreateInput, reindex: bool,
        source: IndexSource | None, timing: IndexTiming,
    ) -> DocumentOutput:
        collection_id = input_data.collection_id
        await self.require_write(user_id, collection_id)
        # Keep existing content deduplication IDs stable across upgrades.
        source_hash = input_data.source_hash or hashlib.md5(
            input_data.content.encode(), usedforsecurity=False
        ).digest()
        target_collection = collection_id if reindex else None

        managed_id = source.file_id if source and source.managed else None
        pinned_id = source.document_id if reindex and source else None
        async with transaction_time("postgres_lookup"), self._uow_factory() as uow:
            existing, previous_pack = await self._target(uow, source_hash, target_collection, pinned_id)
            if existing and previous_pack and not reindex:
                timing.reuse_ratio = 1.0
                with measure("publish"):
                    return await self._reuse(uow, collection_id, existing, previous_pack, source)
            config = await uow.configurations.get_by_collection_id(collection_id)
            if not config:
                raise ValueError("Collection has no configuration")
            profile = await uow.file_profile(managed_id, lock=False) if managed_id else None
            # Only a new managed upload may borrow vectors. Repairs must replace
            # even seemingly unchanged rows from a potentially damaged index.
            reusable = {}
            if source and not reindex and not existing:
                reusable = await uow.reusable_chunks(source, collection_id, self._document_prefix)

        # Large files can spend minutes in the remote embedding service. Release
        # the database connection first and validate all results before writing.
        chunking_config = ChunkingConfig(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            strategy=config.chunking_strategy,
        )
        with measure("chunk"):
            if profile:
                chunks_text, chunk_locations = await asyncio.to_thread(
                    file_chunks, input_data.content, input_data.source_segments or [], profile
                )
            else:
                chunks_text, chunk_locations = anchored_chunks(
                    input_data.content, input_data.source_segments,
                    lambda unit: self._chunker.chunk(unit, chunking_config),
                )
        if reindex and not chunks_text:
            raise SourceConflict("An empty document cannot replace a working index")
        timing.chunks = len(chunks_text)
        copies = []
        missing = []
        for i, text in enumerate(chunks_text):
            donor = reusable.get(text)
            if donor is None:
                missing.append(i)
            else:
                copies.append(ChunkIdentity(donor, i, text, chunk_locations[i]))
        embeddings = []
        resumed = 0
        if missing:
            inputs = [self._document_prefix + chunks_text[i] for i in missing]
            with measure("embed"):
                if source and self._checkpoint_factory and (source.ingest_claim or source.reindex_claim):
                    checkpoint = self._checkpoint_factory(source, collection_id, user_id, config)
                    embeddings = await self._embedding_provider.embed(inputs, checkpoint=checkpoint)
                    resumed = checkpoint.reused
                    source = replace(source, checkpoint_scope=checkpoint.scope)
                else:
                    embeddings = await self._embedding_provider.embed(inputs)
        with measure("validate"):
            validate_embedding_batch(
                embeddings,
                expected_count=len(missing),
                expected_dimensions=config.embedding_dimensions,
            )

        await self.require_write(user_id, collection_id)

        async def store_target(uow: UnitOfWork) -> tuple[Document, Pack, dict[int, UUID]]:
            now = datetime.now(UTC)
            doc_id = existing.id if existing else uuid4()
            document = Document(
                id=doc_id,
                content=input_data.content,
                source_hash=source_hash,
                created_at=existing.created_at if existing else now,
                updated_at=now,
                deleted_at=None,
            )
            pack = Pack(
                id=uuid4(),
                document_id=doc_id,
                created_at=now,
                updated_at=now,
                deleted_at=None,
            )

            if existing:
                await uow.documents.update(document)
            else:
                await uow.documents.create(document)
            retained_ids: dict[int, UUID] = {}
            if previous_pack:
                # Explicit repair only, after full embedding validation, in this same transaction.
                pack = previous_pack
                # Keep citations valid only for the exact same passage. Always refresh vectors.
                for old in await uow.chunks.delete_by_pack_id(pack.id):
                    pos = old.position
                    if (
                        0 <= pos < len(chunks_text)
                        and old.content == chunks_text[pos]
                        and old.source_location == chunk_locations[pos]
                    ):
                        retained_ids[pos] = old.id
            else:
                await uow.packs.create(pack)
            return document, pack, retained_ids

        async def lock_target(uow: UnitOfWork) -> None:
            await uow.lock_index_target(
                collection_id, source_hash, previous_pack.id if previous_pack else None
            )
            if await uow.configurations.get_by_collection_id(collection_id) != config:
                raise SourceConflict("Collection configuration changed during embedding")
            if managed_id and await uow.file_profile(managed_id, lock=True) != profile:
                raise SourceConflict("Chunk settings changed during embedding")

        async def prepare(uow: UnitOfWork) -> tuple[list[Chunk], Finish]:
            await lock_target(uow)
            current, current_pack = await self._target(uow, source_hash, target_collection, pinned_id)
            if not reindex and current and current_pack:
                # Another upload completed first. Reuse its index without replacing it.
                timing.reuse_ratio = 1.0
                return [], lambda: self._reuse(uow, collection_id, current, current_pack, source)
            if (current, current_pack) != (existing, previous_pack):
                raise SourceConflict("Index target changed during embedding")

            document, pack, retained_ids = await store_target(uow)
            chunk_entities = [
                Chunk(
                    id=retained_ids.get(i) or uuid4(),
                    pack_id=pack.id,
                    content=chunks_text[i],
                    embedding=emb,
                    position=i,
                    source_location=chunk_locations[i],
                )
                for i, emb in zip(missing, embeddings, strict=True)
            ]

            async def finish() -> DocumentOutput:
                if source and copies:
                    await uow.copy_vectors(source, collection_id, pack.id, copies)

                properties = [
                    Property(
                        document_id=document.id,
                        key=k,
                        value=v[0],
                        property_type=PropertyType(v[1]),
                    )
                    for k, v in input_data.properties.items()
                ]
                if properties and not existing:
                    await uow.properties.create_batch(properties)

                timing.reuse_ratio = (len(copies) + resumed) / len(chunks_text) if chunks_text else None
                with measure("publish"):
                    await uow.packs.add_to_collection(pack.id, input_data.collection_id)
                    if source:
                        await uow.publish_extraction(
                            source, input_data.collection_id, document.id, reindex=reindex, built=True
                        )

                return DocumentOutput(
                    id=document.id,
                    content=document.content,
                    source_hash=document.source_hash,
                    created_at=document.created_at,
                    updated_at=document.updated_at,
                    deleted_at=document.deleted_at,
                )

            return chunk_entities, finish

        if (self._bulk_publish and source and source.bulk and source.knowledge_id
                and source.ingest_claim and not existing and not copies and not reindex
                and config.embedding_dimensions == 1024):
            with measure("bulk_wait_commit"):
                return await self._bulk_publish(prepare)
        async with transaction_time("postgres_transaction"), self._uow_factory() as uow:
            rows, complete = await prepare(uow)
            if rows or copies:
                with measure("postgres_write"):
                    await uow.chunks.create_batch(rows)
            return await complete()
