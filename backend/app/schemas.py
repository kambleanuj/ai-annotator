"""Pydantic request/response models (the API's public data shapes).

Kept separate from the ORM models so the database layout can change without
breaking the API, and so the API never accidentally leaks internal fields.
"""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.annotation import AIStatus, AnnotationSource, AnnotationType
from app.models.image import ImageStatus
from app.models.work_session import AnnotationMode


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ---------- Projects ----------

class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=5000)


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=5000)
    annotation_mode: AnnotationMode | None = None
    auto_retrain: bool | None = None


class StatusCounts(BaseModel):
    unlabeled: int = 0
    in_progress: int = 0
    done: int = 0


class ProjectOut(ORMModel):
    id: int
    name: str
    description: str | None
    annotation_mode: AnnotationMode
    auto_retrain: bool = False
    created_at: datetime
    updated_at: datetime
    image_count: int = 0
    label_count: int = 0
    status_counts: StatusCounts = StatusCounts()


# ---------- Labels ----------

class LabelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    color: str | None = Field(default=None, description="#rrggbb; auto-picked if omitted")
    synonyms: list[str] = Field(default_factory=list, description="Extra auto-label text prompts for this label")


class LabelUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    color: str | None = None
    synonyms: list[str] | None = None


class LabelOut(ORMModel):
    id: int
    project_id: int
    name: str
    color: str
    position: int
    synonyms: list[str] = []


class LabelOrder(BaseModel):
    label_ids: list[int] = Field(description="All label ids of the project in the new order")


class LabelImportResult(BaseModel):
    created: list[LabelOut]
    skipped: list[str] = Field(description="Names that already existed or were invalid")


# ---------- Images ----------

class ImageOut(ORMModel):
    id: int
    project_id: int
    original_filename: str
    width: int
    height: int
    file_size: int
    original_format: str
    original_mode: str
    exif_orientation: int
    status: ImageStatus
    annotation_revision: int
    file_version: str  # append as ?v=... to file URLs (cache busting)
    created_at: datetime
    updated_at: datetime


class ImageUpdate(BaseModel):
    status: ImageStatus


class ImagePage(BaseModel):
    items: list[ImageOut]
    total: int  # matching the filter
    counts: StatusCounts  # whole project, ignoring the filter


class ImageNeighbors(BaseModel):
    prev_id: int | None
    next_id: int | None
    index: int  # 1-based position within the filtered list
    total: int


class UploadFileResult(BaseModel):
    filename: str
    status: str  # created | duplicate | error
    image_id: int | None = None
    message: str | None = None


class UploadResponse(BaseModel):
    results: list[UploadFileResult]
    created: int
    duplicates: int
    errors: int


# ---------- Annotations ----------
# All coordinates: working-image pixels, origin top-left, x right, y down.

class AnnotationIn(BaseModel):
    id: uuid.UUID = Field(description="Client-generated UUID")
    label_id: int
    type: AnnotationType
    # For type=bbox: the box. For polygons these are ignored (computed from points).
    x: float | None = None
    y: float | None = None
    w: float | None = None
    h: float | None = None
    points: list[list[float]] | None = Field(default=None, max_length=10_000)
    source: AnnotationSource = AnnotationSource.manual
    ai_status: AIStatus | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)


class AnnotationOut(ORMModel):
    id: uuid.UUID
    image_id: int
    label_id: int
    type: AnnotationType
    x: float
    y: float
    w: float
    h: float
    points: list[list[float]] | None
    area: float
    source: AnnotationSource
    ai_status: AIStatus | None
    confidence: float | None
    created_at: datetime
    updated_at: datetime


class AnnotationSave(BaseModel):
    """Full set of annotations for one image (replaces what is stored)."""

    revision: int = Field(description="annotation_revision the client started from")
    annotations: list[AnnotationIn] = Field(max_length=5_000)


class AnnotationSet(BaseModel):
    revision: int
    image_status: ImageStatus
    annotations: list[AnnotationOut]


# ---------- Interaction log (work sessions) ----------
# Counters are cumulative totals for the session; see app/models/work_session.py.

_Count = Field(default=0, ge=0, le=2_000_000_000)


class WorkSessionIn(BaseModel):
    mode: AnnotationMode
    active_ms: int = _Count
    wall_ms: int = _Count
    clicks: int = _Count
    key_presses: int = _Count
    manual_created: int = _Count
    edits: int = _Count
    deletions: int = _Count
    undos: int = _Count
    sam_prompts: int = _Count
    sam_accepted: int = _Count
    auto_runs: int = _Count
    auto_suggested: int = _Count
    auto_accepted: int = _Count
    auto_rejected: int = _Count
    annotations_at_end: int = _Count


class WorkSessionOut(WorkSessionIn, ORMModel):
    id: uuid.UUID
    image_id: int
    created_at: datetime
    updated_at: datetime


class ModeSummary(BaseModel):
    """Totals for one annotation mode (assisted or manual) of a project."""

    mode: AnnotationMode
    sessions: int
    images: int  # distinct images worked on in this mode
    active_s: float
    annotations: int  # annotations now on those images
    clicks: int
    key_presses: int
    s_per_image: float | None
    s_per_annotation: float | None
    actions_per_annotation: float | None  # (clicks + key presses) / annotation


class EffortSummary(BaseModel):
    modes: list[ModeSummary]
    mixed_images: int  # images worked on in BOTH modes (excluded from the per-mode numbers)
