"""Certify an index only in the transaction that published its vectors."""

from alembic import op

revision = "015"
down_revision = "014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Existing indexes have no proven parser/model provenance. Never backfill by assumption.
    op.execute("ALTER TABLE logical_file ADD COLUMN index_fingerprint bytea")


def downgrade() -> None:
    op.execute("ALTER TABLE logical_file DROP COLUMN index_fingerprint")
