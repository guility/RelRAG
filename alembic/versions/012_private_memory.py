"""Keep per-user memory vectors out of all document and collection searches."""

from alembic import op

revision = "012"
down_revision = "011"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # The primary key supports exact cosine search within one user's small memory set.
    # A complete replacement may change dimensions independently for each subject.
    op.execute("""
        CREATE TABLE private_memory (
            owner_sub text NOT NULL,
            memory_id text NOT NULL,
            embedding vector NOT NULL,
            PRIMARY KEY (owner_sub, memory_id)
        )
    """)


def downgrade() -> None:
    op.drop_table("private_memory")
