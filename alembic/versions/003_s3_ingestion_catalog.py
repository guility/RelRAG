"""Add S3-backed logical file catalog, event inbox, and retrieval indexes.

Revision ID: 003
Revises: 002
Create Date: 2026-11-09
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "003"
down_revision: str | None = "002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    op.add_column(
        "collection",
        sa.Column("classification", sa.String(20), nullable=False, server_default="confidential"),
    )
    op.add_column(
        "collection",
        sa.Column("text_search_config", sa.String(32), nullable=False, server_default="simple"),
    )
    op.create_check_constraint(
        "ck_collection_classification",
        "collection",
        "classification IN ('public', 'confidential')",
    )
    op.create_check_constraint(
        "ck_collection_text_search_config",
        "collection",
        "text_search_config IN ('simple', 'russian', 'english')",
    )

    op.create_table(
        "s3_blob",
        sa.Column("domain", sa.String(20), primary_key=True),
        sa.Column("blob_key", sa.Text(), primary_key=True),
        sa.Column("content_sha256", sa.LargeBinary(32), nullable=False),
        sa.Column("byte_size", sa.BigInteger(), nullable=False),
        sa.Column("content_type", sa.String(255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("domain IN ('public', 'confidential')", name="ck_s3_blob_domain"),
        sa.UniqueConstraint("domain", "content_sha256", name="uq_s3_blob_domain_sha256"),
    )

    op.create_table(
        "logical_file",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column("domain", sa.String(20), nullable=False),
        sa.Column("source_bucket", sa.String(255), nullable=False),
        sa.Column("source_key", sa.Text(), nullable=False),
        sa.Column("source_version_id", sa.Text(), nullable=False),
        sa.Column("external_ref_id", sa.Text(), nullable=True),
        sa.Column("display_name", sa.Text(), nullable=False),
        sa.Column("collection_id", sa.UUID(), sa.ForeignKey("collection.id"), nullable=False),
        sa.Column("document_id", sa.UUID(), sa.ForeignKey("document.id"), nullable=True),
        sa.Column("blob_key", sa.Text(), nullable=True),
        sa.Column("content_sha256", sa.LargeBinary(32), nullable=True),
        sa.Column("source_object_deleted", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default="{}"),
        sa.Column("state", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("delete_source", sa.String(20), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("domain IN ('public', 'confidential')", name="ck_logical_file_domain"),
        sa.CheckConstraint(
            "state IN ('pending', 'ready', 'soft_deleted', 'failed')",
            name="ck_logical_file_state",
        ),
        sa.CheckConstraint(
            "delete_source IS NULL OR delete_source IN ('manual', 's3_delete_marker')",
            name="ck_logical_file_delete_source",
        ),
        sa.UniqueConstraint(
            "domain",
            "source_bucket",
            "source_key",
            "source_version_id",
            name="uq_logical_file_s3_version",
        ),
    )
    op.create_index(
        "ix_logical_file_search_scope",
        "logical_file",
        ["domain", "collection_id", "state"],
    )
    op.create_index(
        "ix_logical_file_blob_ref",
        "logical_file",
        ["domain", "blob_key"],
        postgresql_where=sa.text("blob_key IS NOT NULL"),
    )
    op.create_index(
        "ix_logical_file_external_ref",
        "logical_file",
        ["external_ref_id"],
        unique=True,
        postgresql_where=sa.text("external_ref_id IS NOT NULL"),
    )

    op.create_table(
        "s3_external_file_tombstone",
        sa.Column("external_ref_id", sa.Text(), primary_key=True),
        sa.Column("domain", sa.String(20), nullable=False),
        sa.Column("collection_id", sa.UUID(), sa.ForeignKey("collection.id"), nullable=False),
        sa.Column("principal_id", sa.String(255), nullable=False),
        sa.Column("state", sa.String(20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("domain IN ('public', 'confidential')", name="ck_s3_tombstone_domain"),
        sa.CheckConstraint("state IN ('soft_deleted', 'hard_deleted')", name="ck_s3_tombstone_state"),
    )

    op.create_table(
        "s3_event_inbox",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("domain", sa.String(20), nullable=False),
        sa.Column("bucket", sa.String(255), nullable=False),
        sa.Column("object_path", sa.Text(), nullable=False),
        sa.Column("source_version_id", sa.Text(), nullable=True),
        sa.Column("event_type", sa.String(20), nullable=False),
        sa.Column("is_directory", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("kafka_topic", sa.String(255), nullable=False),
        sa.Column("kafka_partition", sa.Integer(), nullable=False),
        sa.Column("kafka_offset", sa.BigInteger(), nullable=False),
        sa.Column("payload", sa.LargeBinary(), nullable=False),
        sa.Column("state", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("domain IN ('public', 'confidential')", name="ck_s3_event_domain"),
        sa.CheckConstraint(
            "event_type IN ('create', 'update', 'delete', 'rename', 'unknown')",
            name="ck_s3_event_type",
        ),
        sa.CheckConstraint(
            "state IN ('pending', 'processing', 'processed', 'failed')",
            name="ck_s3_event_state",
        ),
        sa.UniqueConstraint(
            "kafka_topic",
            "kafka_partition",
            "kafka_offset",
            name="uq_s3_event_kafka_position",
        ),
    )
    op.create_index("ix_s3_event_pending", "s3_event_inbox", ["state", "id"])

    op.create_table(
        "s3_blob_delete_outbox",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("domain", sa.String(20), nullable=False),
        sa.Column("blob_key", sa.Text(), nullable=False),
        sa.Column("state", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("domain IN ('public', 'confidential')", name="ck_s3_blob_delete_domain"),
        sa.CheckConstraint("state IN ('pending', 'processing', 'done')", name="ck_s3_blob_delete_state"),
        sa.UniqueConstraint("domain", "blob_key", name="uq_s3_blob_delete_target"),
    )
    op.create_index("ix_s3_blob_delete_pending", "s3_blob_delete_outbox", ["state", "id"])

    op.create_table(
        "s3_consumer_cursor",
        sa.Column("kafka_topic", sa.String(255), primary_key=True),
        sa.Column("kafka_partition", sa.Integer(), primary_key=True),
        sa.Column("last_durable_offset", sa.BigInteger(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "s3_reconcile_cursor",
        sa.Column("domain", sa.String(20), primary_key=True),
        sa.Column("bucket", sa.String(255), primary_key=True),
        sa.Column("key_marker", sa.Text(), nullable=True),
        sa.Column("version_id_marker", sa.Text(), nullable=True),
        sa.Column("scan_started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("domain IN ('public', 'confidential')", name="ck_s3_reconcile_domain"),
    )

    op.execute(
        "CREATE INDEX ix_chunk_embedding_hnsw ON chunk USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )
    op.execute(
        "CREATE INDEX ix_chunk_content_fts_simple ON chunk USING gin "
        "(to_tsvector('simple', content))"
    )
    op.execute(
        "CREATE INDEX ix_chunk_content_fts_russian ON chunk USING gin "
        "(to_tsvector('russian', content))"
    )
    op.execute(
        "CREATE INDEX ix_chunk_content_fts_english ON chunk USING gin "
        "(to_tsvector('english', content))"
    )
    op.execute("CREATE INDEX ix_chunk_content_trgm ON chunk USING gin (content gin_trgm_ops)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_chunk_content_trgm")
    op.execute("DROP INDEX IF EXISTS ix_chunk_content_fts_english")
    op.execute("DROP INDEX IF EXISTS ix_chunk_content_fts_russian")
    op.execute("DROP INDEX IF EXISTS ix_chunk_content_fts_simple")
    op.execute("DROP INDEX IF EXISTS ix_chunk_embedding_hnsw")
    op.drop_table("s3_reconcile_cursor")
    op.drop_table("s3_consumer_cursor")
    op.drop_index("ix_s3_blob_delete_pending", table_name="s3_blob_delete_outbox")
    op.drop_table("s3_blob_delete_outbox")
    op.drop_index("ix_s3_event_pending", table_name="s3_event_inbox")
    op.drop_table("s3_event_inbox")
    op.drop_index("ix_logical_file_blob_ref", table_name="logical_file")
    op.drop_index("ix_logical_file_external_ref", table_name="logical_file")
    op.drop_table("s3_external_file_tombstone")
    op.drop_index("ix_logical_file_search_scope", table_name="logical_file")
    op.drop_table("logical_file")
    op.drop_table("s3_blob")
    op.drop_constraint("ck_collection_text_search_config", "collection", type_="check")
    op.drop_constraint("ck_collection_classification", "collection", type_="check")
    op.drop_column("collection", "text_search_config")
    op.drop_column("collection", "classification")
