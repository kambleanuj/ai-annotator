"""Uploaded images.

Each image has up to three files on disk (see app/services/storage.py):

- **original** – the exact bytes the user uploaded (never modified, for provenance).
- **working**  – the pixel grid everything else refers to: EXIF rotation applied,
  converted to 8-bit if needed. Annotations, AI models and exports all use this
  grid. If the original is already browser-ready (8-bit JPEG/PNG/WebP without
  rotation), no copy is made and the original *is* the working image.
- **thumbnail** – small WebP for the image grid.

`width`/`height` are the size of the working image, i.e. the coordinate space
of every annotation.
"""

import enum

from sqlalchemy import BigInteger, CheckConstraint, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin
from app.models.project import Project


class ImageStatus(str, enum.Enum):
    """Annotation progress of one image."""

    unlabeled = "unlabeled"
    in_progress = "in_progress"
    done = "done"


class Image(TimestampMixin, Base):
    __tablename__ = "images"
    __table_args__ = (
        # The same file can't be uploaded twice into one project.
        UniqueConstraint("project_id", "sha256", name="uq_images_project_id_sha256"),
        CheckConstraint(
            "status IN ('unlabeled', 'in_progress', 'done')", name="status_valid"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )

    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    # Names of the stored files inside the project's media folder.
    original_file: Mapped[str] = mapped_column(String(100), nullable=False)
    working_file: Mapped[str | None] = mapped_column(String(100), nullable=True)
    thumb_file: Mapped[str] = mapped_column(String(100), nullable=False)

    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)

    # Size of the WORKING image (= annotation coordinate space).
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)

    # Facts about the original, shown in the UI and useful for debugging.
    original_format: Mapped[str] = mapped_column(String(20), nullable=False)  # e.g. "JPEG"
    original_mode: Mapped[str] = mapped_column(String(20), nullable=False)  # Pillow mode, e.g. "I;16"
    exif_orientation: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default="1")

    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=ImageStatus.unlabeled.value,
        server_default=ImageStatus.unlabeled.value, index=True,
    )
    # Incremented on every annotation save. The editor sends the revision it
    # started from; a mismatch means the image was changed elsewhere (e.g. in a
    # second browser tab), and the save is refused instead of silently
    # overwriting the other changes.
    annotation_revision: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")

    project: Mapped[Project] = relationship(back_populates="images")

    @property
    def file_version(self) -> str:
        """Token that changes whenever this id points to different file content.

        File URLs include it (`?v=...`) so browsers can cache image files
        forever without ever showing a stale image (e.g. after the database is
        reset and ids are reused). It's the random UUID stem of the stored file.
        """
        return self.original_file.split(".", 1)[0]
