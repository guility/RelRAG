"""Application entry point and composition root."""

import hmac
import logging
import os
import sys

import falcon.asgi

from relrag import __version__
from relrag.application import index_timing
from relrag.application.use_cases.collection.create_collection import CreateCollectionUseCase
from relrag.application.use_cases.collection.migrate_collection import MigrateCollectionUseCase
from relrag.application.use_cases.document.get_document import GetDocumentUseCase
from relrag.application.use_cases.document.load_document import LoadDocumentUseCase
from relrag.application.use_cases.permission.assign_permission import AssignPermissionUseCase
from relrag.application.use_cases.permission.revoke_permission import RevokePermissionUseCase
from relrag.application.use_cases.search.hybrid_search import HybridSearchUseCase
from relrag.config import get_settings
from relrag.infrastructure.auth.keycloak_provider import KeycloakProvider
from relrag.infrastructure.auth.obo import verify_obo_assertion
from relrag.infrastructure.chunking.recursive_chunker import RecursiveChunker
from relrag.infrastructure.document_parsers.registry import parse_file
from relrag.infrastructure.embedding.provider_factory import create_embedding_provider
from relrag.infrastructure.knowledge import catalogue, ingress
from relrag.infrastructure.knowledge.objects import Originals
from relrag.infrastructure.knowledge.runtime import configured_domain, reader_pool
from relrag.infrastructure.knowledge.search import PublishedSearch
from relrag.infrastructure.permission.permission_checker import RelRAGPermissionChecker
from relrag.infrastructure.persistence.postgres.chat_files import PostgresChatFiles
from relrag.infrastructure.persistence.postgres.chunk_settings import PostgresProfileStore
from relrag.infrastructure.persistence.postgres.connection import create_pool
from relrag.infrastructure.persistence.postgres.private_memories import PostgresMemoryStore
from relrag.infrastructure.persistence.postgres.s3_files import PostgresFileCatalog
from relrag.infrastructure.persistence.postgres.unit_of_work import (
    create_uow_factory,
)
from relrag.infrastructure.s3_ingestion.reindex import PostgresReindexStore
from relrag.infrastructure.s3_ingestion.worker import MAX_OBJECT_BYTES, WORKER_SUBJECT
from relrag.interfaces.api.middleware.auth import AuthMiddleware
from relrag.interfaces.api.middleware.cors import CORSMiddleware
from relrag.interfaces.api.middleware.passthrough import PassthroughResponse
from relrag.interfaces.api.middleware.pool_lifespan import PoolLifespanMiddleware
from relrag.interfaces.api.resources.chunk_settings import ChunkSettingsResource
from relrag.interfaces.api.resources.collections import CollectionResource, CollectionsResource
from relrag.interfaces.api.resources.configurations import ConfigurationsResource
from relrag.interfaces.api.resources.documents import (
    DocumentResource,
    DocumentsResource,
    DocumentsStreamResource,
)
from relrag.interfaces.api.resources.health import HealthResource
from relrag.interfaces.api.resources.knowledge import KnowledgeResource, TransferApp, register
from relrag.interfaces.api.resources.migrate import MigrateResource
from relrag.interfaces.api.resources.models import ModelsResource
from relrag.interfaces.api.resources.permissions import (
    PermissionRevokeResource,
    PermissionsResource,
)
from relrag.interfaces.api.resources.private_chat_files import PrivateChatFiles
from relrag.interfaces.api.resources.private_memories import PrivateMemoriesResource
from relrag.interfaces.api.resources.property_schema import PropertySchemaResource
from relrag.interfaces.api.resources.reindex_file import ReindexFileResource
from relrag.interfaces.api.resources.s3_files import S3FileResource
from relrag.interfaces.api.resources.search import SearchResource
from relrag.interfaces.api.resources.vector_store_search import VectorStoreSearchResource


def main() -> None:
    """CLI entry point."""
    print(f"RelRAG v{__version__}")


def create_relrag_app() -> falcon.asgi.App[falcon.asgi.Request, falcon.asgi.Response]:
    """Composition root - build Falcon app with all dependencies."""
    settings = get_settings()
    # Uvicorn configures its own loggers. Route only the sanitized timing
    # events to stderr when the host has no application logging configured.
    if not index_timing.log.hasHandlers():
        index_timing.log.addHandler(logging.StreamHandler())
        index_timing.log.setLevel(settings.log_level.upper())
    pool = create_pool(settings.database_url)
    uow_factory = create_uow_factory(pool)

    keycloak = (
        KeycloakProvider(
            server_url=settings.keycloak_url,
            realm=settings.keycloak_realm,
            client_id=settings.keycloak_client_id,
            client_secret=settings.keycloak_client_secret,
        )
        if settings.keycloak_client_secret
        else None
    )

    permission_checker = RelRAGPermissionChecker(uow_factory)
    embedding_provider = create_embedding_provider(settings)
    chunker = RecursiveChunker()

    load_document = LoadDocumentUseCase(
        unit_of_work_factory=uow_factory,
        permission_checker=permission_checker,
        chunker=chunker,
        embedding_provider=embedding_provider,
        document_prefix=settings.embedding_document_prefix,
    )
    get_document = GetDocumentUseCase(
        unit_of_work_factory=uow_factory,
        permission_checker=permission_checker,
    )
    create_collection = CreateCollectionUseCase(
        unit_of_work_factory=uow_factory,
    )
    migrate_collection = MigrateCollectionUseCase(
        unit_of_work_factory=uow_factory,
        permission_checker=permission_checker,
        chunker=chunker,
        embedding_provider=embedding_provider,
        document_prefix=settings.embedding_document_prefix,
    )
    assign_permission = AssignPermissionUseCase(
        unit_of_work_factory=uow_factory,
        permission_checker=permission_checker,
    )
    revoke_permission = RevokePermissionUseCase(
        unit_of_work_factory=uow_factory,
        permission_checker=permission_checker,
    )
    hybrid_search = HybridSearchUseCase(
        unit_of_work_factory=uow_factory,
        permission_checker=permission_checker,
        embedding_provider=embedding_provider,
        scope_strategy=settings.search_scope_strategy,
        query_prefix=settings.embedding_query_prefix,
        benchmark_secret=settings.relrag_obo_hmac_secret,
        embedding_space=settings.embedding_space,
    )

    documents_resource = DocumentsResource(load_document, parse_file)
    documents_stream_resource = DocumentsStreamResource(load_document, parse_file)
    document_resource = DocumentResource(get_document)
    collections_resource = CollectionsResource(create_collection, uow_factory)
    collection_resource = CollectionResource(uow_factory, permission_checker)
    migrate_resource = MigrateResource(migrate_collection)
    permissions_resource = PermissionsResource(
        uow_factory, permission_checker, assign_permission
    )
    permission_revoke_resource = PermissionRevokeResource(revoke_permission)
    configurations_resource = ConfigurationsResource(uow_factory)
    models_resource = ModelsResource()
    domain = configured_domain()
    reader = reader_pool(settings) if domain else None
    search_control = create_pool(settings.database_url, min_size=1, max_size=6) if domain else None
    resource = None
    if domain and reader and search_control:
        from relrag.infrastructure.document_parsers.registry import supported_extensions

        resource = KnowledgeResource(
            catalogue, ingress, pool, Originals(domain), supported_extensions(), MAX_OBJECT_BYTES,
            max(1, int(os.getenv("RELRAG_KB_QUEUE_LIMIT", "10000"))),
            max(1, int(os.getenv("RELRAG_KB_TRANSFERS", "8"))),
            max(1, min(6, int(os.getenv("RELRAG_KB_DOWNLOADS", "4")))),
            PublishedSearch(search_control, reader, domain.name, embedding_provider, settings),
            hmac.digest(domain.dedup_secret, b"relrag/knowledge-cursors/v1", "sha256"),
        )
    search_resource = SearchResource(hybrid_search, resource)
    vector_store_search_resource = VectorStoreSearchResource(hybrid_search, resource)
    s3_file_resource = S3FileResource(PostgresFileCatalog(pool), permission_checker)
    private_memories = PrivateMemoriesResource(
        PostgresMemoryStore(pool, settings.memory_space, not settings.embedding_model_revision)
    )
    chat_files = PrivateChatFiles(
        PostgresChatFiles(pool),
        embedding_provider,
        chunker,
        settings.embedding_dimensions,
        parse_file,
        settings=settings,
        query_prefix=settings.embedding_query_prefix,
    )
    property_schema_resource = PropertySchemaResource(uow_factory, permission_checker)
    health_resource = HealthResource()

    cors_origins = [
        o.strip() for o in settings.cors_origins.split(",") if o.strip()
    ]
    app = TransferApp(
        middleware=[
            CORSMiddleware(cors_origins),
            PassthroughResponse(),
            PoolLifespanMiddleware(pool),
            *([PoolLifespanMiddleware(reader)] if reader else []),
            *([PoolLifespanMiddleware(search_control)] if search_control else []),
            AuthMiddleware(verify_obo_assertion,
                keycloak,
                obo_secret=settings.relrag_obo_hmac_secret,
                require_passthrough=settings.relrag_require_passthrough,
                obo_audience=settings.relrag_obo_audience,
                obo_issuers={
                    issuer.strip()
                    for issuer in settings.relrag_obo_issuers.split(",")
                    if issuer.strip()
                },
            ),
        ],
    )

    async def log_exception(req, resp, ex, params):
        import traceback
        traceback.print_exception(type(ex), ex, ex.__traceback__, file=sys.stderr)
        resp.status = falcon.HTTP_500
        resp.media = {"title": "500 Internal Server Error"}

    from relrag.domain.exceptions import EmbeddingSpaceMismatch
    from relrag.infrastructure.embedding.openai_provider import EmbeddingsUnavailable

    async def incompatible(req, resp, ex, params):
        resp.status = falcon.HTTP_409
        resp.media = {
            "error": "embedding_space_mismatch",
            "detail": "Reindex the affected knowledge base with the current model revision before searching.",
        }


    async def unavailable(req, resp, ex, params):
        resp.status = falcon.HTTP_503
        resp.media = {"error": "embeddings_unavailable"}

    app.add_error_handler(Exception, log_exception)
    app.add_error_handler(EmbeddingsUnavailable, unavailable)
    app.add_error_handler(EmbeddingSpaceMismatch, incompatible)
    app.add_route("/v1/health", health_resource)
    app.add_route("/v1/health/ready", health_resource, suffix="ready")
    app.add_route("/v1/models", models_resource)
    app.add_route("/v1/documents/stream", documents_stream_resource)
    app.add_route("/v1/documents", documents_resource)
    app.add_route("/v1/documents/{document_id}", document_resource)
    app.add_route("/v1/collections", collections_resource)
    app.add_route("/v1/collections/{collection_id}", collection_resource)
    app.add_route("/v1/collections/{collection_id}/migrate", migrate_resource)
    app.add_route("/v1/collections/{collection_id}/permissions", permissions_resource)
    app.add_route(
        "/v1/collections/{collection_id}/permissions/{subject}",
        permission_revoke_resource,
    )
    app.add_route("/v1/configurations", configurations_resource)
    app.add_route("/v1/collections/{collection_id}/search", search_resource)
    app.add_route(
        "/v1/vector_stores/{vector_store_id}/search",
        vector_store_search_resource,
    )
    app.add_route("/v1/external/memories", private_memories)
    app.add_route("/v1/external/memories/search", private_memories, suffix="search")
    app.add_route("/v1/external/chat-files/{file_id:uuid}", chat_files)
    app.add_route("/v1/external/chat-files/{file_id:uuid}/search", chat_files, suffix="search")
    app.add_route("/v1/external/files/{file_reference}", s3_file_resource)
    app.add_route("/v1/external/files/{file_reference}/restore", s3_file_resource, suffix="restore")
    app.add_route(
        "/v1/external/files/chunking/{knowledge_id}",
        ChunkSettingsResource(PostgresProfileStore(pool), permission_checker),
    )
    app.add_route(
        "/v1/external/files/{file_reference}/reindex",
        ReindexFileResource(PostgresReindexStore(pool, load_document, WORKER_SUBJECT, MAX_OBJECT_BYTES), permission_checker),
    )
    app.add_route(
        "/v1/external/files/{file_reference}/content",
        s3_file_resource,
        suffix="content",
    )
    app.add_route("/v1/collections/{collection_id}/s3/files", s3_file_resource, suffix="catalog")
    app.add_route("/v1/external/files/retention/{collection_id}", s3_file_resource, suffix="retention")
    app.add_route(
        "/v1/collections/{collection_id}/external/knowledge-memberships",
        s3_file_resource,
        suffix="knowledge_memberships",
    )
    app.add_route(
        "/v1/collections/{collection_id}/property-schema",
        property_schema_resource,
    )

    if resource:
        from botocore.exceptions import BotoCoreError, ClientError
        from psycopg import OperationalError
        from psycopg_pool import PoolTimeout

        from relrag.application.knowledge import unavailable as temporary_failure
        from relrag.interfaces.api.resources.knowledge import rejected

        async def dependency_unavailable(req, resp, ex, params):
            await rejected(req, resp, temporary_failure(), params)

        for error in (OSError, BotoCoreError, ClientError, OperationalError, PoolTimeout):
            app.add_error_handler(error, dependency_unavailable)
        register(app, resource)
    return app


async def run_server() -> None:
    """Run uvicorn server."""
    import uvicorn

    app = create_relrag_app()
    uvicorn.run(app, host="0.0.0.0", port=8000)
