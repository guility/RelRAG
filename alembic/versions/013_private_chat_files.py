"""Keep personal attachments and their passages out of shared document search."""

from alembic import op

revision = "013"
down_revision = "012"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE private_chat_file (
            owner_sub text NOT NULL,
            file_id uuid NOT NULL,
            digest bytea NOT NULL,
            content text NOT NULL,
            preview bytea,
            state text NOT NULL CHECK (state IN ('pending','ready','failed')),
            PRIMARY KEY (owner_sub, file_id)
        )
    """)
    op.execute("""
        CREATE TABLE private_chat_chunk (
            owner_sub text NOT NULL,
            file_id uuid NOT NULL,
            position integer NOT NULL,
            content text NOT NULL,
            location jsonb,
            embedding vector NOT NULL,
            PRIMARY KEY (owner_sub, file_id, position),
            FOREIGN KEY (owner_sub, file_id)
                REFERENCES private_chat_file (owner_sub, file_id) ON DELETE CASCADE
        )
    """)


def downgrade():
    op.drop_table("private_chat_chunk")
    op.drop_table("private_chat_file")
