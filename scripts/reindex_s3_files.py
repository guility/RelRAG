"""Refresh explicit live S3 references from verified originals. Dry-run unless --apply."""

import argparse
import asyncio
import hashlib
import hmac

from relrag.application.dto.document_dto import DocumentCreateInput
from relrag.application.use_cases.document.load_document import IndexSource, LoadDocumentUseCase
from relrag.config import get_settings
from relrag.infrastructure.chunking.recursive_chunker import RecursiveChunker
from relrag.infrastructure.document_parsers.registry import parse_file
from relrag.infrastructure.embedding.provider_factory import create_embedding_provider
from relrag.infrastructure.permission.permission_checker import RelRAGPermissionChecker
from relrag.infrastructure.persistence.postgres.connection import create_pool
from relrag.infrastructure.persistence.postgres.unit_of_work import create_uow_factory
from relrag.infrastructure.s3_ingestion.config import load_domain_configs
from relrag.infrastructure.s3_ingestion.worker import WORKER_SUBJECT, S3IngestionWorker


async def _run(args) -> None:
    settings = get_settings()
    domains = load_domain_configs()
    if not domains:
        raise RuntimeError("No S3 ingestion domains are configured")

    pool = create_pool(settings.database_url, min_size=2, max_size=20)
    await pool.open()
    try:
        uow_factory = create_uow_factory(pool)
        load_document = LoadDocumentUseCase(
            unit_of_work_factory=uow_factory,
            permission_checker=RelRAGPermissionChecker(uow_factory),
            chunker=RecursiveChunker(),
            embedding_provider=create_embedding_provider(settings),
        )
        (domain,) = (d for d in domains if d.name == args.domain)
        worker = S3IngestionWorker(pool, domain, load_document)
        for ref in dict.fromkeys(args.references):
            async with pool.connection() as conn:
                cur = await conn.execute(
                    """SELECT lf.blob_key, lf.display_name, lf.content_sha256, d.source_hash, d.id, lf.id, lf.source_version_id
                       FROM logical_file lf JOIN document d ON lf.document_id=d.id
                       WHERE lf.domain=%s AND lf.collection_id=%s AND lf.external_ref_id=%s
                       AND lf.state='ready' AND lf.deleted_at IS NULL AND d.deleted_at IS NULL
                       AND NOT EXISTS (SELECT 1 FROM s3_external_file_tombstone t WHERE
                           t.external_ref_id=lf.external_ref_id AND t.domain=lf.domain)
                       AND NOT EXISTS (SELECT 1 FROM logical_file n WHERE n.domain=lf.domain
                           AND n.external_ref_id=lf.external_ref_id AND n.created_at>lf.created_at)""",
                    (domain.name, worker.collection_id, ref),
                )
                (
                    (blob, name, digest, source_hash, document_id, file_id, version),
                ) = await cur.fetchall()
            data, mime = worker._read_canonical_blob(blob)
            if (
                hashlib.sha256(data).digest() != digest
                or hmac.digest(domain.dedup_secret, digest, "sha256") != source_hash
            ):
                raise ValueError(f"Original or identity mismatch for {ref}")
            parsed = parse_file(data, name, mime)
            if not parsed.source_segments:
                raise ValueError(f"No target coordinates for {ref}")
            print(ref, name, len(parsed.source_segments), flush=True)
            if args.apply:
                result = await load_document.execute(
                    WORKER_SUBJECT,
                    DocumentCreateInput(
                        collection_id=worker.collection_id,
                        content=parsed.text,
                        properties=parsed.properties,
                        source_hash=source_hash,
                        source_segments=parsed.source_segments,
                    ),
                    reindex=True,
                    source=IndexSource(file_id, version, digest, parsed.preview),
                )
                if result.id != document_id:
                    raise ValueError("Document identity changed")
    finally:
        await pool.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--domain", required=True)
    cli.add_argument("--apply", action="store_true")
    cli.add_argument("references", nargs="+")
    asyncio.run(_run(cli.parse_args()))
