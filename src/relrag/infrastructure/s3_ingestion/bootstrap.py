"""Seed local public/confidential search indexes for the Compose prototype."""

import os
from uuid import UUID

import psycopg

from relrag.config import get_settings

PUBLIC_CONFIG_ID = UUID("4e9749c2-9b62-4a52-8d9e-46f19afeb5a1")
CONFIDENTIAL_CONFIG_ID = UUID("7c5ce884-ddce-4e95-9955-206a8fdd89cc")
PUBLIC_COLLECTION_ID = UUID("c97613e4-5130-42fe-a956-19f24696d510")
CONFIDENTIAL_COLLECTION_ID = UUID("fb794bb0-24e9-4dc8-8812-1b2dbbd3b9c8")


def bootstrap() -> None:
    settings = get_settings()
    public_collection_id = UUID(os.getenv("RELRAG_PUBLIC_COLLECTION_ID", str(PUBLIC_COLLECTION_ID)))
    confidential_collection_id = UUID(
        os.getenv("RELRAG_CONFIDENTIAL_COLLECTION_ID", str(CONFIDENTIAL_COLLECTION_ID))
    )
    public_config_id = UUID(os.getenv("RELRAG_PUBLIC_CONFIG_ID", str(PUBLIC_CONFIG_ID)))
    confidential_config_id = UUID(
        os.getenv("RELRAG_CONFIDENTIAL_CONFIG_ID", str(CONFIDENTIAL_CONFIG_ID))
    )
    with psycopg.connect(settings.database_url) as conn:
        with conn.transaction():
            for config_id, name in (
                (public_config_id, "Prototype public index"),
                (confidential_config_id, "Prototype confidential index"),
            ):
                conn.execute(
                    """
                    INSERT INTO configuration (
                        id, chunking_strategy, embedding_model, embedding_dimensions,
                        chunk_size, chunk_overlap, name
                    ) VALUES (%s, 'recursive', %s, %s, 1000, 150, %s)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    (config_id, settings.embedding_model, settings.embedding_dimensions, name),
                )
            conn.execute(
                """
                INSERT INTO collection (
                    id, configuration_id, created_at, updated_at, name,
                    classification, text_search_config
                ) VALUES (%s, %s, now(), now(), 'Public knowledge', 'public', 'simple')
                ON CONFLICT (id) DO NOTHING
                """,
                (public_collection_id, public_config_id),
            )
            conn.execute(
                """
                INSERT INTO collection (
                    id, configuration_id, created_at, updated_at, name,
                    classification, text_search_config
                ) VALUES (%s, %s, now(), now(), 'Confidential knowledge', 'confidential', 'russian')
                ON CONFLICT (id) DO NOTHING
                """,
                (confidential_collection_id, confidential_config_id),
            )


if __name__ == "__main__":
    bootstrap()
