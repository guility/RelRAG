"""Track hard deletion of original S3 object versions.

Revision ID: 004
Revises: 003
Create Date: 2026-11-09
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "004"
down_revision: str | None = "003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "s3_source_delete_outbox",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("domain", sa.String(20), nullable=False),
        sa.Column("source_bucket", sa.String(255), nullable=False),
        sa.Column("source_key", sa.Text(), nullable=False),
        sa.Column("source_version_id", sa.Text(), nullable=False),
        sa.Column("state", sa.String(20), nullable=False, server_default="pending"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("domain IN ('public', 'confidential')", name="ck_s3_source_delete_domain"),
        sa.CheckConstraint("state IN ('pending', 'processing', 'done')", name="ck_s3_source_delete_state"),
        sa.UniqueConstraint(
            "domain",
            "source_bucket",
            "source_key",
            "source_version_id",
            name="uq_s3_source_delete_target",
        ),
    )
    op.create_index("ix_s3_source_delete_pending", "s3_source_delete_outbox", ["domain", "state", "id"])


def downgrade() -> None:
    op.drop_index("ix_s3_source_delete_pending", table_name="s3_source_delete_outbox")
    op.drop_table("s3_source_delete_outbox")
