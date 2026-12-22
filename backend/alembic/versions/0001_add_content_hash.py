"""add content_hash to documents

Revision ID: 0001_add_content_hash
Revises:
Create Date: 2026-12-17
"""
from alembic import op

revision = "0001_add_content_hash"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        "ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash VARCHAR(64)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_documents_content_hash ON documents (content_hash)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_documents_content_hash")
    op.execute("ALTER TABLE documents DROP COLUMN IF EXISTS content_hash")
