"""Entrypoint for the standalone S3 event-consumer and indexing worker."""

import asyncio
import logging
from functools import partial

from relrag.application.use_cases.document.load_document import LoadDocumentUseCase
from relrag.config import get_settings
from relrag.infrastructure.chunking.recursive_chunker import RecursiveChunker
from relrag.infrastructure.embedding.provider_factory import create_embedding_provider
from relrag.infrastructure.knowledge.objects import Originals
from relrag.infrastructure.knowledge.runtime import configured_domain, reader_pool
from relrag.infrastructure.knowledge.worker import run as publish_knowledge
from relrag.infrastructure.permission.permission_checker import RelRAGPermissionChecker
from relrag.infrastructure.persistence.postgres.bulk import publish
from relrag.infrastructure.persistence.postgres.connection import create_pool
from relrag.infrastructure.persistence.postgres.embedding_batches import PostgresEmbeddingBatches
from relrag.infrastructure.persistence.postgres.unit_of_work import create_uow_factory
from relrag.infrastructure.s3_ingestion.bulk import Cohort
from relrag.infrastructure.s3_ingestion.config import load_domain_configs
from relrag.infrastructure.s3_ingestion.event_consumer import consume_domain_events
from relrag.infrastructure.s3_ingestion.worker import S3IngestionWorker
from relrag.infrastructure.s3_ingestion.write_buffer import BufferedProvider


async def _run() -> None:
    settings = get_settings()
    domains = load_domain_configs()
    if not domains:
        raise RuntimeError("No S3 ingestion domains are configured")

    pool = create_pool(settings.database_url, min_size=2, max_size=20)
    knowledge_domain = configured_domain()
    reader = reader_pool(settings) if knowledge_domain else None
    await pool.open()
    try:
        uow_factory = create_uow_factory(pool)
        load_document = LoadDocumentUseCase(
            unit_of_work_factory=uow_factory,
            permission_checker=RelRAGPermissionChecker(uow_factory),
            chunker=RecursiveChunker(),
            embedding_provider=BufferedProvider(create_embedding_provider(settings)),
            document_prefix=settings.embedding_document_prefix,
            bulk_publish=Cohort(partial(publish, pool), 4, 0.02).submit,
            checkpoint_factory=partial(PostgresEmbeddingBatches, pool),
        )
        tasks = []
        if knowledge_domain and reader:
            await reader.open()
            tasks.append(
                asyncio.create_task(
                    publish_knowledge(pool, reader, Originals(knowledge_domain), settings)
                )
            )
        for domain in domains:
            worker = S3IngestionWorker(pool, domain, load_document)
            if worker.poll_interval is None:
                tasks.append(asyncio.create_task(consume_domain_events(pool, domain)))
            tasks.append(asyncio.create_task(worker.run()))
        await asyncio.gather(*tasks)
    finally:
        if reader:
            await reader.close()
        await pool.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_run())


if __name__ == "__main__":
    main()
