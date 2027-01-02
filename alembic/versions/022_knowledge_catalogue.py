"""Independent memberships, durable receipts and immutable search generations."""

from alembic import op

revision = "022"
down_revision = "021"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE kb_base (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            domain text NOT NULL, name text NOT NULL, grants jsonb NOT NULL,
            retention_days integer NOT NULL DEFAULT 45 CHECK (retention_days BETWEEN 1 AND 3650),
            revision uuid NOT NULL DEFAULT gen_random_uuid(),
            generation uuid NOT NULL DEFAULT gen_random_uuid()
        );
        CREATE INDEX kb_grants ON kb_base USING gin(grants);
        CREATE TABLE kb_commands (
            domain text NOT NULL, actor text NOT NULL, key text NOT NULL,
            digest text NOT NULL, result jsonb NOT NULL,
            PRIMARY KEY(domain, actor, key)
        );
        CREATE TABLE kb_objects (
            object_key text PRIMARY KEY, created_at timestamptz NOT NULL DEFAULT now(),
            retired_at timestamptz, swept_at timestamptz
        );
        CREATE INDEX kb_sweep ON kb_objects(retired_at, swept_at, created_at);
        CREATE TABLE kb_files (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            domain text NOT NULL, origin uuid NOT NULL REFERENCES kb_base,
            actor text NOT NULL, external_id text NOT NULL,
            UNIQUE(domain, actor, external_id)
        );
        CREATE TABLE kb_versions (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(), file_id uuid NOT NULL REFERENCES kb_files ON DELETE CASCADE,
            source_version text NOT NULL, filename text NOT NULL, media_type text NOT NULL,
            size_bytes bigint NOT NULL CHECK (size_bytes >= 0), sha256 text NOT NULL,
            object_key text NOT NULL UNIQUE REFERENCES kb_objects,
            UNIQUE(file_id, source_version), UNIQUE(file_id, id)
        );
        CREATE TABLE kb_jobs (
            id uuid PRIMARY KEY DEFAULT gen_random_uuid(), knowledge_id uuid NOT NULL REFERENCES kb_base,
            file_id uuid NOT NULL, version_id uuid NOT NULL, etag uuid NOT NULL,
            state text NOT NULL DEFAULT 'accepted' CHECK (state IN (
                'accepted','processing','indexing','awaiting_publication','published','failed','superseded','withdrawn'
            )),
            attempt integer NOT NULL DEFAULT 0, claim uuid, lease_until timestamptz,
            next_attempt_at timestamptz, error text, updated_at timestamptz NOT NULL DEFAULT now(),
            accepted_at timestamptz NOT NULL DEFAULT now(), published_at timestamptz, generation_id uuid,
            FOREIGN KEY(file_id, version_id) REFERENCES kb_versions(file_id, id) ON DELETE CASCADE
        );
        CREATE INDEX kb_pending ON kb_jobs(accepted_at, id)
            WHERE state IN ('accepted','processing','indexing','awaiting_publication');
        CREATE INDEX kb_version_jobs ON kb_jobs(file_id, version_id);
        CREATE TABLE kb_operations (
            knowledge_id uuid NOT NULL REFERENCES kb_base, actor text NOT NULL, operation_id uuid NOT NULL,
            kind text NOT NULL CHECK (kind IN ('upload','reindex')), digest text, canonical_id uuid NOT NULL,
            work_id uuid REFERENCES kb_jobs ON DELETE SET NULL,
            token uuid, deadline timestamptz, started_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY(knowledge_id, actor, operation_id)
        );
        CREATE INDEX kb_work ON kb_operations(work_id);
        CREATE TABLE kb_members (
            knowledge_id uuid NOT NULL REFERENCES kb_base, file_id uuid NOT NULL, version_id uuid NOT NULL,
            etag uuid NOT NULL, state text NOT NULL DEFAULT 'attached' CHECK (state IN ('attached','retained')),
            deletion_id uuid, expires_at timestamptz,
            work_id uuid NOT NULL REFERENCES kb_jobs ON DELETE CASCADE,
            published_id uuid REFERENCES kb_jobs ON DELETE SET NULL,
            PRIMARY KEY(knowledge_id, file_id),
            FOREIGN KEY(file_id, version_id) REFERENCES kb_versions(file_id, id) ON DELETE CASCADE
        );
        CREATE INDEX kb_bindings ON kb_members(file_id);
        CREATE INDEX kb_publication ON kb_members(knowledge_id, published_id) WHERE state = 'attached';
        CREATE INDEX kb_deadlines ON kb_members(expires_at) WHERE state = 'retained';
        CREATE TABLE kb_segments (
            work_id uuid NOT NULL REFERENCES kb_jobs ON DELETE CASCADE, element_id uuid NOT NULL,
            position integer NOT NULL, location jsonb NOT NULL, content text NOT NULL,
            embedding vector NOT NULL, embedding_space text NOT NULL,
            terms tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED,
            PRIMARY KEY (work_id, element_id)
        );
        CREATE INDEX kb_lexical ON kb_segments USING gin(terms)
    """)


def downgrade() -> None:
    op.execute("""
        DROP TABLE kb_segments, kb_members, kb_operations, kb_jobs, kb_versions,
            kb_files, kb_objects, kb_commands, kb_base
    """)
