"""Seed local public/confidential search indexes for the Compose prototype."""

import os
from uuid import UUID

import psycopg

from relrag.config import get_settings

PUBLIC_CONFIG_ID = UUID("6f619139-fef3-4c92-9cb6-673fc0fd6823")
CONFIDENTIAL_CONFIG_ID = UUID("d2f216b6-0a00-4d60-a105-46ec5c4a1d94")
PUBLIC_COLLECTION_ID = UUID("19f6144c-8113-46e6-9521-605e5c888769")
CONFIDENTIAL_COLLECTION_ID = UUID("566766d5-6627-49a0-97a5-cb82a26eeb07")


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
