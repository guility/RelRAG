"""Record vector compatibility at the same transaction boundary as each publication."""

from alembic import op

revision = "017"
down_revision = "016"
branch_labels = None
depends_on = None

_TABLES = ("pack", "private_chat_file", "private_memory")


def upgrade() -> None:
    # NULL is an unversioned pre-upgrade index. A migration cannot infer its model revision.
    for table in _TABLES:
        op.execute(f"ALTER TABLE {table} ADD COLUMN embedding_space text")


def downgrade() -> None:
    # Never silently present pinned vectors to binaries that cannot interpret their tags.
    for table in _TABLES:
        op.execute(f"""
            DO $$
            BEGIN
                IF EXISTS (SELECT 1 FROM {table} WHERE embedding_space NOT LIKE 'legacy:%') THEN
                    RAISE EXCEPTION 'Restore the original model and reindex {table} before downgrade';
                END IF;
            END $$;
        """)
    for table in _TABLES:
        op.execute(f"ALTER TABLE {table} DROP COLUMN embedding_space")
