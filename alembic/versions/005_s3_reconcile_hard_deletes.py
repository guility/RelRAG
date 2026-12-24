"""Track source versions seen during S3 reconciliation.

Revision ID: 005
Revises: 004
Create Date: 2026-11-09
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "005"
down_revision: str | None = "004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "logical_file",
        sa.Column("last_reconciled_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_logical_file_s3_reconcile",
        "logical_file",
        ["domain", "source_bucket", "created_at", "id"],
        postgresql_where=sa.text("NOT source_object_deleted"),
    )


def downgrade() -> None:
    op.drop_index("ix_logical_file_s3_reconcile", table_name="logical_file")
    op.drop_column("logical_file", "last_reconciled_at")
