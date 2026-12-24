"""Retain a version-bound extraction while its vector index is pending."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "011"
down_revision = "010"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("logical_file", sa.Column("extraction", JSONB, nullable=True))
    op.add_column("logical_file", sa.Column("preview", sa.LargeBinary(), nullable=True))
    op.add_column(
        "s3_event_inbox", sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True)
    )


def downgrade():
    op.drop_column("s3_event_inbox", "claimed_at")
    op.drop_column("logical_file", "preview")
    op.drop_column("logical_file", "extraction")
