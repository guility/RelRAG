"""Pin an incremental search manifest for the lifetime of a parallel read."""

from alembic import op

revision = "023"
down_revision = "022"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE kb_base ADD COLUMN epoch bigint NOT NULL DEFAULT 0;
        CREATE TABLE kb_manifest (
            knowledge_id uuid NOT NULL REFERENCES kb_base, file_id uuid NOT NULL,
            work_id uuid PRIMARY KEY REFERENCES kb_jobs ON DELETE CASCADE,
            since bigint NOT NULL, until_epoch bigint, retired_at timestamptz
        );
        CREATE INDEX kb_active_epoch ON kb_manifest(knowledge_id,until_epoch,since);
        CREATE UNIQUE INDEX kb_current ON kb_manifest(knowledge_id,file_id) WHERE until_epoch IS NULL;
        INSERT INTO kb_manifest(knowledge_id,file_id,work_id,since)
            SELECT knowledge_id,file_id,published_id,0 FROM kb_members
            WHERE state='attached' AND published_id IS NOT NULL;
        CREATE FUNCTION kb_switch() RETURNS trigger LANGUAGE plpgsql AS $$
        DECLARE
            next_epoch bigint;
        BEGIN
            IF OLD.published_id IS NOT DISTINCT FROM NEW.published_id THEN
                RETURN NULL;
            END IF;
            UPDATE kb_base SET epoch=epoch+1 WHERE id=OLD.knowledge_id RETURNING epoch INTO next_epoch;
            UPDATE kb_manifest SET until_epoch=next_epoch,retired_at=clock_timestamp()
              WHERE work_id=OLD.published_id;
            IF NEW.published_id IS NOT NULL THEN
                INSERT INTO kb_manifest(knowledge_id,file_id,work_id,since)
                    VALUES(NEW.knowledge_id,NEW.file_id,NEW.published_id,next_epoch);
            END IF;
            RETURN NULL;
        END $$;
        CREATE TRIGGER kb_switch AFTER UPDATE OF published_id OR DELETE ON kb_members
            FOR EACH ROW EXECUTE FUNCTION kb_switch()
    """)


def downgrade() -> None:
    op.execute("""
        DROP TRIGGER kb_switch ON kb_members;
        DROP FUNCTION kb_switch();
        DROP TABLE kb_manifest;
        ALTER TABLE kb_base DROP COLUMN epoch
    """)
