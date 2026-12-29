"""Accelerate pack lookups and keep bulk ingest independently recoverable."""

from alembic import op

revision = "020"
down_revision = "019"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.get_context().autocommit_block():
        # Only a failed concurrent build leaves an invalid index.
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_chunk_pack_position ON chunk(pack_id,position)"
        )
        op.execute("CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_pack_document ON pack(document_id)")
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_file_document ON logical_file(document_id)"
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_inbox_source ON s3_event_inbox(domain,bucket,object_path,source_version_id)"
        )
    op.execute("""
        DO $$ BEGIN
          IF EXISTS (SELECT FROM pg_index WHERE NOT indisvalid AND indexrelid IN
            ('ix_chunk_pack_position'::regclass,'ix_pack_document'::regclass,
             'ix_file_document'::regclass,'ix_inbox_source'::regclass))
          THEN RAISE EXCEPTION 'Invalid ingest index. Repair the concurrent build before retrying.';
          END IF;
        END $$""")
    op.execute("ALTER TABLE s3_event_inbox ADD COLUMN bulk boolean NOT NULL DEFAULT false")
    op.execute("""CREATE TABLE chunk_load (
        id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        rows_written integer NOT NULL DEFAULT 0,
        touched timestamptz NOT NULL DEFAULT now(),
        sealed boolean NOT NULL DEFAULT false,
        indexed boolean NOT NULL DEFAULT false
    )""")


def downgrade() -> None:
    # Never detach live children on rollback. Older readers already query the parent.
    op.execute("""DO $$ BEGIN IF EXISTS (SELECT FROM chunk_load)
        THEN RAISE EXCEPTION 'Keep populated chunk segments attached. Roll back the application only.';
        END IF; END $$""")
    op.execute("DROP TABLE chunk_load")
    op.execute("ALTER TABLE s3_event_inbox DROP COLUMN bulk")
    for name in (
        "ix_chunk_pack_position",
        "ix_pack_document",
        "ix_file_document",
        "ix_inbox_source",
    ):
        op.drop_index(name)
