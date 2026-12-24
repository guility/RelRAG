"""Delay retries for temporary S3 ingestion failures.

Revision ID: 010
Revises: 009
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "010"
down_revision: str | None = "009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "s3_event_inbox",
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_s3_event_pending_due",
        "s3_event_inbox",
        ["domain", "state", "next_attempt_at", "id"],
        postgresql_where=sa.text("state = 'pending'"),
    )


def downgrade() -> None:
    op.drop_index("ix_s3_event_pending_due", table_name="s3_event_inbox")
    op.drop_column("s3_event_inbox", "next_attempt_at")
