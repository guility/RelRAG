"""Separate the fixed ownership token from its renewable expiry."""

from alembic import op

revision = "016"
down_revision = "015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE s3_reindex_job
        ADD COLUMN lease_until timestamptz,
        ADD COLUMN operation_id uuid,
        ADD COLUMN attempts integer NOT NULL DEFAULT 0
    """)
    op.execute("ALTER TABLE logical_file ADD COLUMN index_operation_id uuid")
    # Stop legacy workers before upgrading. Their publication has no ownership check.
    op.execute("""
        UPDATE s3_reindex_job SET lease_until=claimed_at + interval '60 seconds', attempts=1
        WHERE claimed_at IS NOT NULL AND status IS NULL
    """)


def downgrade() -> None:
    op.execute("ALTER TABLE logical_file DROP COLUMN index_operation_id")
    op.execute(
        "ALTER TABLE s3_reindex_job DROP COLUMN operation_id, DROP COLUMN lease_until, DROP COLUMN attempts"
    )
