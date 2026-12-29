"""Opt-in per-format indexing, scoped to an Open WebUI knowledge base."""

from alembic import op

revision = "019"
down_revision = "018"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE s3_file_profile (
            collection_id uuid NOT NULL REFERENCES collection(id) ON DELETE CASCADE,
            knowledge_id text NOT NULL,
            file_type text NOT NULL,
            profile jsonb NOT NULL CHECK (jsonb_typeof(profile)='object'),
            PRIMARY KEY (collection_id, knowledge_id, file_type)
        )
    """)


def downgrade() -> None:
    op.execute("DROP TABLE s3_file_profile")
