"""Interaction logging: projects.annotation_mode and the work_sessions table.

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COUNTERS = (
    "active_ms", "wall_ms", "clicks", "key_presses", "manual_created", "edits", "deletions", "undos",
    "sam_prompts", "sam_accepted", "auto_runs", "auto_suggested", "auto_accepted", "auto_rejected",
    "annotations_at_end",
)


def upgrade() -> None:
    with op.batch_alter_table("projects") as batch:
        batch.add_column(sa.Column("annotation_mode", sa.String(10), nullable=False, server_default="assisted"))
        batch.create_check_constraint(op.f("ck_projects_annotation_mode_valid"), "annotation_mode IN ('assisted', 'manual')")

    op.create_table(
        "work_sessions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("image_id", sa.Integer(), nullable=False),
        sa.Column("mode", sa.String(10), nullable=False),
        *[sa.Column(name, sa.Integer(), nullable=False) for name in COUNTERS],
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("mode IN ('assisted', 'manual')", name="ck_work_sessions_mode_valid"),
        sa.ForeignKeyConstraint(
            ["image_id"], ["images.id"], name=op.f("fk_work_sessions_image_id_images"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_work_sessions")),
    )
    op.create_index(op.f("ix_work_sessions_image_id"), "work_sessions", ["image_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_work_sessions_image_id"), table_name="work_sessions")
    op.drop_table("work_sessions")
    with op.batch_alter_table("projects") as batch:
        batch.drop_constraint(op.f("ck_projects_annotation_mode_valid"), type_="check")
        batch.drop_column("annotation_mode")
