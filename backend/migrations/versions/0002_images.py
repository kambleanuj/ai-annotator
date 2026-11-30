"""Create images table.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "images",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("original_filename", sa.String(255), nullable=False),
        sa.Column("original_file", sa.String(100), nullable=False),
        sa.Column("working_file", sa.String(100), nullable=True),
        sa.Column("thumb_file", sa.String(100), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("file_size", sa.BigInteger(), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("original_format", sa.String(20), nullable=False),
        sa.Column("original_mode", sa.String(20), nullable=False),
        sa.Column("exif_orientation", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("status", sa.String(20), nullable=False, server_default="unlabeled"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_images"),
        sa.ForeignKeyConstraint(
            ["project_id"], ["projects.id"],
            name="fk_images_project_id_projects", ondelete="CASCADE",
        ),
        sa.UniqueConstraint("project_id", "sha256", name="uq_images_project_id_sha256"),
        sa.CheckConstraint(
            "status IN ('unlabeled', 'in_progress', 'done')", name="ck_images_status_valid"
        ),
    )
    op.create_index("ix_images_project_id", "images", ["project_id"])
    op.create_index("ix_images_status", "images", ["status"])


def downgrade() -> None:
    op.drop_index("ix_images_status", table_name="images")
    op.drop_index("ix_images_project_id", table_name="images")
    op.drop_table("images")
