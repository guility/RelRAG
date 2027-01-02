"""Maintain the vector and admission indexes as staged segments arrive."""

from alembic import op

revision = "024"
down_revision = "023"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE INDEX kb_receiving ON kb_operations(actor,deadline) WHERE token IS NOT NULL;
        CREATE INDEX kb_job_history ON kb_jobs(knowledge_id,file_id);
        CREATE INDEX kb_failed_cleanup ON kb_jobs(updated_at)
            WHERE state IN ('superseded','withdrawn','failed')
    """)
    for dimensions in (1024, 1536, 2048):
        kind = "halfvec" if dimensions == 2048 else "vector"
        op.execute(
            f"CREATE INDEX kb_hnsw_{dimensions} ON kb_segments USING hnsw "
            f"((embedding::{kind}({dimensions})) {kind}_cosine_ops) "
            f"WHERE vector_dims(embedding)={dimensions}"
        )


def downgrade() -> None:
    op.execute("""
        DROP INDEX kb_receiving, kb_job_history, kb_failed_cleanup,
            kb_hnsw_1024, kb_hnsw_1536, kb_hnsw_2048
    """)
