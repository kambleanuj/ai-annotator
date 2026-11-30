"""Annotations: one labeled object on one image.

Coordinate convention (used everywhere in this project):
pixels of the image's *working image* (see models/image.py), origin at the
top-left corner, x to the right, y down. Values are floats (sub-pixel).

- `type="bbox"`:    the box is (x, y, w, h); `points` is NULL.
- `type="polygon"`: `points` is [[x, y], ...] (>= 3 vertices, implicitly closed);
                    (x, y, w, h) is its bounding box, computed by the server.

`source` records who created it (manual / SAM click / auto-label detector) and
`ai_status` records what the user did with an AI suggestion. Both feed the
effort evaluation (Phases 5–7).
"""

import enum
import uuid

from sqlalchemy import JSON, CheckConstraint, Float, ForeignKey, Integer, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin


class AnnotationType(str, enum.Enum):
    bbox = "bbox"
    polygon = "polygon"


class AnnotationSource(str, enum.Enum):
    manual = "manual"
    sam = "sam"  # click-to-segment
    auto = "auto"  # open-vocabulary detector (auto-label)


class AIStatus(str, enum.Enum):
    accepted_unchanged = "accepted_unchanged"
    modified = "modified"
    rejected = "rejected"


class Annotation(TimestampMixin, Base):
    __tablename__ = "annotations"
    __table_args__ = (
        CheckConstraint("type IN ('bbox', 'polygon')", name="type_valid"),
        CheckConstraint("source IN ('manual', 'sam', 'auto')", name="source_valid"),
        CheckConstraint(
            "ai_status IS NULL OR ai_status IN ('accepted_unchanged', 'modified', 'rejected')",
            name="ai_status_valid",
        ),
        CheckConstraint("w > 0 AND h > 0", name="size_positive"),
    )

    # Client-generated UUID: the editor creates ids itself, so undo/redo and
    # autosave can refer to the same object before and after it is saved.
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # No cascade: a label that is still used can't be deleted by accident (the
    # API asks the user to confirm and deletes the annotations explicitly).
    # DEFERRED: checked at COMMIT, not per row. Deleting a whole project
    # cascades to its labels AND (via images) to its annotations; Postgres runs
    # those cascades in an internal order where the label check could come
    # before the annotations are gone. At commit time everything is consistent.
    label_id: Mapped[int] = mapped_column(
        ForeignKey("labels.id", deferrable=True, initially="DEFERRED"), nullable=False, index=True
    )
    type: Mapped[str] = mapped_column(String(10), nullable=False)

    x: Mapped[float] = mapped_column(Float, nullable=False)
    y: Mapped[float] = mapped_column(Float, nullable=False)
    w: Mapped[float] = mapped_column(Float, nullable=False)
    h: Mapped[float] = mapped_column(Float, nullable=False)
    points: Mapped[list[list[float]] | None] = mapped_column(JSON, nullable=True)
    area: Mapped[float] = mapped_column(Float, nullable=False)

    source: Mapped[str] = mapped_column(
        String(10), nullable=False, default=AnnotationSource.manual.value,
        server_default=AnnotationSource.manual.value,
    )
    ai_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Position in the editor's list (set from the list order on every save), so
    # the UI and exports show annotations in a stable, user-visible order.
    # (created_at can't do this: annotations saved together share a timestamp.)
    sort_order: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
