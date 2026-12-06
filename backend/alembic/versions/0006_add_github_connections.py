"""add github_connections table for encrypted per-session PAT vault

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-01 02:25:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

# revision identifiers, used by Alembic.
revision: str = "0006"
down_revision: Union[str, None] = "0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "github_connections",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("session_key_hash", sa.String(length=64), nullable=False),
        sa.Column("github_login", sa.String(length=100), nullable=False),
        sa.Column("github_name", sa.String(length=200), nullable=True),
        sa.Column("avatar_url", sa.Text(), nullable=True),
        sa.Column("scopes", JSONB(), nullable=False, server_default="[]"),
        sa.Column("encrypted_pat", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_github_connections_session_key_hash", "github_connections", ["session_key_hash"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_github_connections_session_key_hash", table_name="github_connections")
    op.drop_table("github_connections")
