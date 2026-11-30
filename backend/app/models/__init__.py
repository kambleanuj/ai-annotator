"""ORM models. Import every model here so Alembic sees all tables."""

from app.models.annotation import AIStatus, Annotation, AnnotationSource, AnnotationType
from app.models.image import Image, ImageStatus
from app.models.project import Label, Project, SuggestionFeedback
from app.models.work_session import COUNTER_FIELDS, AnnotationMode, WorkSession

__all__ = [
    "AIStatus", "Annotation", "AnnotationSource", "AnnotationType",
    "Image", "ImageStatus", "Label", "Project", "SuggestionFeedback",
    "COUNTER_FIELDS", "AnnotationMode", "WorkSession",
]
