"""Opt-in composition for independent knowledge bases."""

import os

from psycopg_pool import AsyncConnectionPool

from relrag.config import Settings
from relrag.infrastructure.persistence.postgres.connection import create_pool
from relrag.infrastructure.s3_ingestion.config import S3DomainConfig, load_domain_configs


def configured_domain() -> S3DomainConfig | None:
    if os.getenv("RELRAG_COMPATIBLE_API", "").lower() not in {"true", "1"}:
        return None
    name = os.getenv("RELRAG_COMPATIBLE_DOMAIN", "public")
    for domain in load_domain_configs():
        if domain.name == name:
            return domain
    raise RuntimeError("Missing storage domain for independent knowledge bases")


def reader_pool(settings: Settings) -> AsyncConnectionPool:
    url = os.getenv("RELRAG_READER_DATABASE_URL") or settings.database_url
    return create_pool(url, min_size=2, max_size=12)
