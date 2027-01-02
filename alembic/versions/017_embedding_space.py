"""Record vector compatibility at the same transaction boundary as each publication."""

from alembic import op
from psycopg import sql

revision = "017"
down_revision = "016"
branch_labels = None
depends_on = None

_TABLES = ("pack", "private_chat_file", "private_memory")


def upgrade() -> None:
    # NULL is an unversioned pre-upgrade index. A migration cannot infer its model revision.
    for table in _TABLES:
        op.execute(sql.SQL("ALTER TABLE {} ADD COLUMN embedding_space text").format(sql.Identifier(table)).as_string())


def downgrade() -> None:
    # Never silently present pinned vectors to binaries that cannot interpret their tags.
    for table in _TABLES:
        op.execute(sql.SQL("""
            DO $$
            BEGIN
                IF EXISTS (SELECT 1 FROM {table} WHERE embedding_space NOT LIKE 'legacy:%') THEN
                    RAISE EXCEPTION {message};
                END IF;
            END $$;
        """).format(
            table=sql.Identifier(table),
            message=sql.Literal(f"Restore the original model and reindex {table} before downgrade"),
        ).as_string())
    for table in _TABLES:
        op.execute(sql.SQL("ALTER TABLE {} DROP COLUMN embedding_space").format(sql.Identifier(table)).as_string())
