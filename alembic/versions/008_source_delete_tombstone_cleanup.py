"""Link hard-delete source cleanup to external-file tombstones.

Revision ID: 008
Revises: 007
Create Date: 2026-11-10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "008"
down_revision: str | None = "007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "s3_source_delete_outbox",
        sa.Column("external_ref_id", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("s3_source_delete_outbox", "external_ref_id")
