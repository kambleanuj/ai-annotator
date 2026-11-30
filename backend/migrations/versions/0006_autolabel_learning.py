"""Auto-label improvements: label synonyms and suggestion feedback.

- labels.synonyms: extra text prompts per label ("cigarette butt" for "cigarette").
- suggestion_feedback: every accept / reject of an auto-label suggestion with its
  score, so a per-label confidence threshold can be learned.

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-29
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("labels") as batch:
        batch.add_column(sa.Column("synonyms", sa.JSON(), nullable=False, server_default="[]"))

    op.create_table(
        "suggestion_feedback",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("label_id", sa.Integer(), nullable=False),
        sa.Column("image_id", sa.Integer(), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("accepted", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["label_id"], ["labels.id"], name=op.f("fk_suggestion_feedback_label_id_labels"),
                                ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["image_id"], ["images.id"], name=op.f("fk_suggestion_feedback_image_id_images"),
                                ondelete="CASCADE"),
    )
    op.create_index(op.f("ix_suggestion_feedback_label_id"), "suggestion_feedback", ["label_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_suggestion_feedback_label_id"), table_name="suggestion_feedback")
    op.drop_table("suggestion_feedback")
    with op.batch_alter_table("labels") as batch:
        batch.drop_column("synonyms")
