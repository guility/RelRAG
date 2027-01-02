"""Queue a refresh of one authenticated reference without transferring its bytes."""

from alembic import op

revision = "014"
down_revision = "013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE s3_reindex_job (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            domain text NOT NULL,
            collection_id uuid NOT NULL,
            knowledge_id text NOT NULL,
            external_ref_id text NOT NULL,
            logical_id uuid NOT NULL,
            source_version_id text NOT NULL,
            content_sha256 bytea NOT NULL,
            document_id uuid NOT NULL,
            claimed_at timestamptz,
            finished_at timestamptz,
            status smallint
        )
    """)
    op.execute("""
        CREATE UNIQUE INDEX uq_s3_reindex_active ON s3_reindex_job
            (logical_id, knowledge_id, source_version_id, content_sha256, document_id)
            WHERE status IS NULL
    """)
    op.execute("""
        CREATE INDEX ix_s3_reindex_pending ON s3_reindex_job
            (domain, collection_id, id) WHERE status IS NULL
    """)
    op.execute("""
        CREATE INDEX ix_s3_reindex_cleanup ON s3_reindex_job (finished_at)
            WHERE finished_at IS NOT NULL
    """)


def downgrade() -> None:
    op.drop_table("s3_reindex_job")
