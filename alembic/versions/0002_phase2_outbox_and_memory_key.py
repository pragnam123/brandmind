"""Phase 2 schema: outbox_posts table and memory subject_key.

Revision ID: 0002_phase2_outbox_and_memory_key
Revises: 0001_initial_schema
Create Date: 2026-12-16
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0002_phase2_outbox"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "memories",
        sa.Column("subject_key", sa.String(length=160), nullable=False, server_default=""),
    )
    op.create_index("ix_memories_subject_key", "memories", ["subject_key"])

    op.create_table(
        "outbox_posts",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "workspace_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "approval_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("approvals.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("channel", sa.String(length=64), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("idempotency_key", sa.String(length=160), nullable=False),
        sa.Column("simulated", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("workspace_id", "idempotency_key", name="uq_outbox_workspace_idempotency"),
    )
    op.create_index("ix_outbox_posts_workspace_id", "outbox_posts", ["workspace_id"])
    op.create_index("ix_outbox_posts_run_id", "outbox_posts", ["run_id"])


def downgrade() -> None:
    op.drop_table("outbox_posts")
    op.drop_index("ix_memories_subject_key", table_name="memories")
    op.drop_column("memories", "subject_key")
