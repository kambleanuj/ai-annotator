"""Read and save the annotations of one image.

The editor keeps the full list of an image's annotations in memory (that makes
undo/redo simple) and autosaves by sending the whole list. The server compares
it with what is stored and inserts / updates / deletes rows accordingly, all in
one transaction.

Optimistic locking: the client sends the `revision` it loaded. If someone else
saved in the meantime (another tab), the revision differs and we answer 409
instead of silently overwriting their work.
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_image_or_404
from app.db.session import get_db
from app.models import Annotation, AnnotationType, Image, ImageStatus, Label
from app.schemas import AnnotationOut, AnnotationSave, AnnotationSet
from app.services.geometry import GeometryError, check_min_size, normalize_bbox, normalize_polygon

router = APIRouter(tags=["annotations"])

# Columns compared to decide whether a stored annotation changed.
_FIELDS = ("label_id", "type", "x", "y", "w", "h", "points", "area", "source", "ai_status", "confidence", "sort_order")
_GEOMETRY = ("type", "x", "y", "w", "h", "points")


def _current(db: Session, image: Image) -> AnnotationSet:
    rows = db.scalars(
        select(Annotation).where(Annotation.image_id == image.id).order_by(Annotation.sort_order, Annotation.id)
    )
    return AnnotationSet(
        revision=image.annotation_revision,
        image_status=ImageStatus(image.status),
        annotations=[AnnotationOut.model_validate(a) for a in rows],
    )


@router.get("/images/{image_id}/annotations", response_model=AnnotationSet)
def get_annotations(image_id: int, db: Session = Depends(get_db)) -> AnnotationSet:
    return _current(db, get_image_or_404(db, image_id))


@router.put("/images/{image_id}/annotations", response_model=AnnotationSet)
def save_annotations(image_id: int, body: AnnotationSave, db: Session = Depends(get_db)) -> AnnotationSet:
    # Lock the image row so two concurrent saves can't both pass the revision check.
    image = db.scalar(select(Image).where(Image.id == image_id).with_for_update())
    if image is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image not found.")
    if body.revision != image.annotation_revision:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "These annotations were changed elsewhere (another tab?). Reload the image to continue.",
        )

    label_ids = set(db.scalars(select(Label.id).where(Label.project_id == image.project_id)))
    existing = {a.id: a for a in db.scalars(select(Annotation).where(Annotation.image_id == image.id))}
    seen: set = set()
    validated: list[dict] = []
    for n, a in enumerate(body.annotations, start=1):
        if a.id in seen:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Annotation #{n}: duplicate id.")
        seen.add(a.id)
        if a.label_id not in label_ids:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, f"Annotation #{n}: label does not belong to this project."
            )
        try:
            if a.type == AnnotationType.bbox:
                if None in (a.x, a.y, a.w, a.h):
                    raise GeometryError("A box needs x, y, w and h.")
                geom = normalize_bbox(a.x, a.y, a.w, a.h, image.width, image.height)
            else:
                if not a.points:
                    raise GeometryError("A polygon needs points.")
                geom = normalize_polygon(a.points, image.width, image.height)
            # Minimum size only for new or reshaped annotations (see check_min_size).
            old = existing.get(a.id)
            shape = {"type": a.type.value, "x": geom.x, "y": geom.y, "w": geom.w, "h": geom.h, "points": geom.points}
            if old is None or any(getattr(old, f) != shape[f] for f in _GEOMETRY):
                check_min_size(geom)
        except GeometryError as e:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Annotation #{n}: {e}") from e

        validated.append({
            "id": a.id, "label_id": a.label_id, "type": a.type.value,
            "x": geom.x, "y": geom.y, "w": geom.w, "h": geom.h, "points": geom.points, "area": geom.area,
            "source": a.source.value, "ai_status": a.ai_status.value if a.ai_status else None,
            "confidence": a.confidence,
            "sort_order": n - 1,
        })

    new_ids = [v["id"] for v in validated if v["id"] not in existing]
    if new_ids and db.scalar(select(Annotation.id).where(Annotation.id.in_(new_ids)).limit(1)) is not None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "An annotation id is already used by another image.")
    for values in validated:
        row = existing.pop(values["id"], None)
        if row is None:
            db.add(Annotation(image_id=image.id, **values))
        elif any(getattr(row, f) != values[f] for f in _FIELDS):
            for f in _FIELDS:
                setattr(row, f, values[f])
    for row in existing.values():  # not in the new list => deleted by the user
        db.delete(row)

    # Status follows the work automatically, except "done", which only the user sets.
    if validated and image.status == ImageStatus.unlabeled.value:
        image.status = ImageStatus.in_progress.value
    elif not validated and image.status == ImageStatus.in_progress.value:
        image.status = ImageStatus.unlabeled.value

    image.annotation_revision += 1
    db.commit()
    db.refresh(image)
    return _current(db, image)
