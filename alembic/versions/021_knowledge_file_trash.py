"""Pin the grace period at the last Open WebUI membership removal."""

from alembic import op

revision = "021"
down_revision = "020"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE collection ADD COLUMN knowledge_trash_days integer NOT NULL DEFAULT 45
            CHECK (knowledge_trash_days BETWEEN 1 AND 3650)
    """)
    op.execute("""
        CREATE TABLE knowledge_file_trash (
            file_id uuid PRIMARY KEY REFERENCES logical_file(id) ON DELETE CASCADE,
            knowledge_id text NOT NULL,
            previous_state text NOT NULL CHECK (previous_state IN ('ready','pending','failed')),
            keep_blob boolean NOT NULL,
            expires_at timestamptz NOT NULL
        )
    """)
    op.execute("CREATE INDEX ix_knowledge_file_trash_expiry ON knowledge_file_trash (expires_at)")


def downgrade() -> None:
    op.execute("""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM knowledge_file_trash) THEN
                RAISE EXCEPTION 'Restore or expire retained files before downgrade';
            END IF;
        END $$
    """)
    op.drop_table("knowledge_file_trash")
    op.drop_column("collection", "knowledge_trash_days")
