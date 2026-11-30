"""Projects and their user-defined labels.

Labels belong to exactly one project. There is no global or built-in label
list anywhere in the code: every class name the app (and later the AI models)
ever sees comes from these rows.
"""

from typing import TYPE_CHECKING

from sqlalchemy import JSON, Boolean, CheckConstraint, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.image import Image


class Project(TimestampMixin, Base):
    """A labeling project: a set of images plus its own label set."""

    __tablename__ = "projects"
    __table_args__ = (CheckConstraint("annotation_mode IN ('assisted', 'manual')", name="annotation_mode_valid"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    # "assisted": SAM + auto-label available. "manual": all AI tools hidden in the
    # editor and refused by the API (baseline for the effort comparison).
    annotation_mode: Mapped[str] = mapped_column(
        String(10), nullable=False, default="assisted", server_default="assisted"
    )
    # Retrain the project model by itself as more images are marked done (app/services/project_model.py).
    auto_retrain: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="false")

    # passive_deletes: deleting a project is ONE "DELETE FROM projects" and the
    # database's ON DELETE CASCADE removes labels, images and annotations. (If
    # SQLAlchemy deleted the labels itself first, it would hit annotations that
    # still reference them.)
    labels: Mapped[list["Label"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Label.position",
    )
    images: Mapped[list["Image"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", passive_deletes=True
    )


class Label(TimestampMixin, Base):
    """One class name + display color, ordered within its project."""

    __tablename__ = "labels"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_labels_project_id_name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    # Hex color like "#ff8800"; validated at the API layer.
    color: Mapped[str] = mapped_column(String(7), nullable=False)
    # Sort order in the UI; also decides the 1–9 keyboard shortcut.
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    # Extra text prompts for auto-label ("cigarette butt" for "cigarette"); detections
    # for any of them become this label. The name itself is always searched too.
    synonyms: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list, server_default="[]")

    project: Mapped[Project] = relationship(back_populates="labels")


class SuggestionFeedback(TimestampMixin, Base):
    """One accept / reject decision on an auto-label suggestion (for learned thresholds)."""

    __tablename__ = "suggestion_feedback"

    id: Mapped[int] = mapped_column(primary_key=True)
    label_id: Mapped[int] = mapped_column(ForeignKey("labels.id", ondelete="CASCADE"), nullable=False, index=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id", ondelete="CASCADE"), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    accepted: Mapped[bool] = mapped_column(Boolean, nullable=False)
