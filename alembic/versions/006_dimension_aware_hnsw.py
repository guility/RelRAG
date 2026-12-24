"""Allow separate HNSW expression indexes for embedding dimensions.

Revision ID: 006
Revises: 005
"""

from collections.abc import Sequence

from alembic import op

revision: str = "006"
down_revision: str | None = "005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Keep existing 1536D rows intact while allowing the 1024D Giga model.
    # pgvector requires an expression index and a partial predicate for each
    # distinct dimension when the column itself is unconstrained.
    op.execute("DROP INDEX IF EXISTS ix_chunk_embedding_hnsw")
    op.execute(
        "ALTER TABLE chunk ALTER COLUMN embedding TYPE vector USING embedding::vector"
    )
    for dimensions in (1024, 1536):
        op.execute(
            f"CREATE INDEX ix_chunk_embedding_hnsw_{dimensions} "
            "ON chunk USING hnsw "
            f"((embedding::vector({dimensions})) vector_cosine_ops) "
            "WITH (m = 16, ef_construction = 64) "
            f"WHERE vector_dims(embedding) = {dimensions}"
        )


def downgrade() -> None:
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM chunk WHERE vector_dims(embedding) <> 1536) THEN "
        "RAISE EXCEPTION 'Cannot downgrade while chunk rows are not 1536-dimensional'; "
        "END IF; END $$"
    )
    op.execute("DROP INDEX IF EXISTS ix_chunk_embedding_hnsw_1024")
    op.execute("DROP INDEX IF EXISTS ix_chunk_embedding_hnsw_1536")
    op.execute(
        "ALTER TABLE chunk ALTER COLUMN embedding TYPE vector(1536) "
        "USING embedding::vector(1536)"
    )
    op.execute(
        "CREATE INDEX ix_chunk_embedding_hnsw ON chunk USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )
