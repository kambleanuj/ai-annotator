"""Create annotations table; add images.annotation_revision.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "annotations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("image_id", sa.Integer(), nullable=False),
        sa.Column("label_id", sa.Integer(), nullable=False),
        sa.Column("type", sa.String(10), nullable=False),
        sa.Column("x", sa.Float(), nullable=False),
        sa.Column("y", sa.Float(), nullable=False),
        sa.Column("w", sa.Float(), nullable=False),
        sa.Column("h", sa.Float(), nullable=False),
        sa.Column("points", sa.JSON(), nullable=True),
        sa.Column("area", sa.Float(), nullable=False),
        sa.Column("source", sa.String(10), nullable=False, server_default="manual"),
        sa.Column("ai_status", sa.String(20), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_annotations"),
        sa.ForeignKeyConstraint(
            ["image_id"], ["images.id"], name="fk_annotations_image_id_images", ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["label_id"], ["labels.id"], name="fk_annotations_label_id_labels",
            deferrable=True, initially="DEFERRED",
        ),
        sa.CheckConstraint("type IN ('bbox', 'polygon')", name="ck_annotations_type_valid"),
        sa.CheckConstraint("source IN ('manual', 'sam', 'auto')", name="ck_annotations_source_valid"),
        sa.CheckConstraint(
            "ai_status IS NULL OR ai_status IN ('accepted_unchanged', 'modified', 'rejected')",
            name="ck_annotations_ai_status_valid",
        ),
        sa.CheckConstraint("w > 0 AND h > 0", name="ck_annotations_size_positive"),
    )
    op.create_index("ix_annotations_image_id", "annotations", ["image_id"])
    op.create_index("ix_annotations_label_id", "annotations", ["label_id"])
    with op.batch_alter_table("images") as batch:
        batch.add_column(sa.Column("annotation_revision", sa.Integer(), nullable=False, server_default="0"))


def downgrade() -> None:
    with op.batch_alter_table("images") as batch:
        batch.drop_column("annotation_revision")
    op.drop_index("ix_annotations_label_id", table_name="annotations")
    op.drop_index("ix_annotations_image_id", table_name="annotations")
    op.drop_table("annotations")
