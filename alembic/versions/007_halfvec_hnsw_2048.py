"""Add a half-precision HNSW expression index for 2048D vectors.

Revision ID: 007
Revises: 006
"""

from collections.abc import Sequence

from alembic import op

revision: str = "007"
down_revision: str | None = "006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # pgvector HNSW indexes support vector up to 2,000 dimensions and halfvec
    # up to 4,000. Keep the stored float32 vector for exact reranking while the
    # ANN candidate index uses half precision.
    op.execute(
        "CREATE INDEX ix_chunk_embedding_hnsw_halfvec_2048 "
        "ON chunk USING hnsw "
        "((embedding::halfvec(2048)) halfvec_cosine_ops) "
        "WITH (m = 16, ef_construction = 64) "
        "WHERE vector_dims(embedding) = 2048"
    )


def downgrade() -> None:
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM chunk WHERE vector_dims(embedding) = 2048) THEN "
        "RAISE EXCEPTION 'Cannot downgrade while chunk rows are 2048-dimensional'; "
        "END IF; END $$"
    )
    op.execute("DROP INDEX IF EXISTS ix_chunk_embedding_hnsw_halfvec_2048")
