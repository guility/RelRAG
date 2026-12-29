"""Keep validated embedding batches private to a live S3 upload or refresh."""

from alembic import op
from psycopg import sql

revision = "018"
down_revision = "017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE s3_embedding_batch (
            logical_id uuid NOT NULL REFERENCES logical_file(id) ON DELETE CASCADE,
            event_id bigint REFERENCES s3_event_inbox(id) ON DELETE CASCADE,
            reindex_id bigint REFERENCES s3_reindex_job(id) ON DELETE CASCADE,
            batch_start integer NOT NULL CHECK(batch_start >= 0),
            scope bytea NOT NULL,
            input_hash bytea NOT NULL,
            payload bytea NOT NULL,
            checksum bytea NOT NULL,
            expires_at timestamptz NOT NULL,
            CHECK(num_nonnulls(event_id, reindex_id) = 1),
            UNIQUE NULLS NOT DISTINCT (logical_id, event_id, reindex_id, batch_start)
        )
    """)
    op.execute("CREATE INDEX ix_batch_expiry ON s3_embedding_batch(expires_at)")
    for column in ("event_id", "reindex_id"):
        op.execute(sql.SQL(
            "CREATE INDEX {index} ON s3_embedding_batch({column}) WHERE {column} IS NOT NULL"
        ).format(index=sql.Identifier(f"ix_batch_{column}"), column=sql.Identifier(column)).as_string())

    # Terminal transitions include exhausted retries, even if the original
    # worker was killed and cannot run cleanup. Pending retries keep progress.
    for table, column, condition in (
        ("s3_event_inbox", "event_id", sql.SQL("NEW.state IN ('processed','failed')")),
        ("s3_reindex_job", "reindex_id", sql.SQL("NEW.status IS NOT NULL")),
        ("logical_file", "logical_id", sql.SQL("""
            NEW.deleted_at IS NOT NULL OR NEW.metadata IS DISTINCT FROM OLD.metadata
            OR NEW.document_id IS DISTINCT FROM OLD.document_id
            OR NEW.content_sha256 IS DISTINCT FROM OLD.content_sha256
            OR NEW.source_version_id IS DISTINCT FROM OLD.source_version_id
        """)),
    ):
        name = sql.Identifier(f"purge_batches_{column}")
        op.execute(sql.SQL("""
            CREATE FUNCTION {name}() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                DELETE FROM s3_embedding_batch WHERE {column}=NEW.id;
                RETURN NEW;
            END; $$
        """).format(name=name, column=sql.Identifier(column)).as_string())
        op.execute(sql.SQL("""
            CREATE TRIGGER {name} AFTER UPDATE ON {table}
                FOR EACH ROW WHEN ({condition}) EXECUTE FUNCTION {name}()
        """).format(name=name, table=sql.Identifier(table), condition=condition).as_string())


def downgrade() -> None:
    for table, column in (
        ("s3_event_inbox", "event_id"),
        ("s3_reindex_job", "reindex_id"),
        ("logical_file", "logical_id"),
    ):
        name = sql.Identifier(f"purge_batches_{column}")
        op.execute(sql.SQL("DROP TRIGGER {} ON {}").format(name, sql.Identifier(table)).as_string())
        op.execute(sql.SQL("DROP FUNCTION {}()").format(name).as_string())
    op.execute("DROP TABLE s3_embedding_batch")
