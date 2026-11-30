"""Image upload, listing, navigation, file serving and status updates."""

from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_image_or_404, get_project_or_404
from app.db.session import get_db
from app.models import Image, ImageStatus
from app.schemas import (
    ImageNeighbors,
    ImageOut,
    ImagePage,
    ImageUpdate,
    StatusCounts,
    UploadFileResult,
    UploadResponse,
)
from app.api.project_model import maybe_retrain
from app.services import storage
from app.services.uploads import handle_upload

router = APIRouter(tags=["images"])

# A URL carrying the right ?v= token always maps to the same bytes, so the
# browser may cache it forever. Without the token, the browser must revalidate.
IMMUTABLE_CACHE = {"Cache-Control": "public, max-age=31536000, immutable"}
NO_CACHE = {"Cache-Control": "no-cache"}
# Explicit types: Python 3.11's mimetypes table doesn't know .webp.
MEDIA_TYPES = {
    ".jpg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
    ".tif": "image/tiff", ".bmp": "image/bmp",
}


@router.post("/projects/{project_id}/images", response_model=UploadResponse)
def upload_images(
    project_id: int,
    files: list[UploadFile] = File(..., description="Images (JPG/PNG/WebP/TIFF/BMP) and/or .zip archives"),
    db: Session = Depends(get_db),
) -> UploadResponse:
    """Upload one or more images or zip archives.

    Always answers 200 with a per-file report (created / duplicate / error), so
    one broken file doesn't fail the whole batch. A plain `def` endpoint:
    FastAPI runs it in a worker thread, so image decoding doesn't block the server.
    """
    get_project_or_404(db, project_id)
    report = handle_upload(db, project_id, [(f.filename or "unnamed", f.file) for f in files])
    results = [UploadFileResult(**r.__dict__) for r in report.results]
    return UploadResponse(
        results=results,
        created=sum(r.status == "created" for r in results),
        duplicates=sum(r.status == "duplicate" for r in results),
        errors=sum(r.status == "error" for r in results),
    )


def _counts(db: Session, project_id: int) -> StatusCounts:
    c = StatusCounts()
    for st, n in db.execute(
        select(Image.status, func.count()).where(Image.project_id == project_id).group_by(Image.status)
    ):
        setattr(c, st, n)
    return c


@router.get("/projects/{project_id}/images", response_model=ImagePage)
def list_images(
    project_id: int,
    status_filter: ImageStatus | None = Query(None, alias="status"),
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> ImagePage:
    """Images in upload order, optionally filtered by status, with paging."""
    get_project_or_404(db, project_id)
    q = select(Image).where(Image.project_id == project_id)
    if status_filter is not None:
        q = q.where(Image.status == status_filter.value)
    total = db.scalar(select(func.count()).select_from(q.subquery())) or 0
    items = list(db.scalars(q.order_by(Image.id).offset(offset).limit(limit)))
    return ImagePage(
        items=[ImageOut.model_validate(i) for i in items], total=total, counts=_counts(db, project_id)
    )


@router.get("/images/{image_id}", response_model=ImageOut)
def get_image(image_id: int, db: Session = Depends(get_db)) -> Image:
    return get_image_or_404(db, image_id)


@router.get("/images/{image_id}/neighbors", response_model=ImageNeighbors)
def image_neighbors(
    image_id: int,
    status_filter: ImageStatus | None = Query(None, alias="status"),
    db: Session = Depends(get_db),
) -> ImageNeighbors:
    """Previous/next image ids (upload order) for ←/→ navigation.

    With a status filter, navigation stays inside that filter (e.g. only
    "unlabeled" images), even if the current image itself no longer matches.
    """
    image = get_image_or_404(db, image_id)
    base = select(Image.id).where(Image.project_id == image.project_id)
    if status_filter is not None:
        base = base.where(Image.status == status_filter.value)
    prev_id = db.scalar(base.where(Image.id < image.id).order_by(Image.id.desc()).limit(1))
    next_id = db.scalar(base.where(Image.id > image.id).order_by(Image.id).limit(1))
    before = db.scalar(select(func.count()).select_from(base.where(Image.id < image.id).subquery())) or 0
    total = db.scalar(select(func.count()).select_from(base.subquery())) or 0
    return ImageNeighbors(prev_id=prev_id, next_id=next_id, index=before + 1, total=total)


@router.get("/images/{image_id}/file")
def image_file(
    image_id: int,
    variant: Literal["working", "original", "thumb"] = "working",
    v: str | None = Query(None, description="file_version from the image metadata (enables long-term caching)"),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Serve image bytes. `working` is what the editor shows and annotations refer to."""
    image = get_image_or_404(db, image_id)
    path = {
        "working": storage.working_path,
        "original": storage.original_path,
        "thumb": storage.thumb_path,
    }[variant](image)
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image file is missing on disk.")
    headers = dict(IMMUTABLE_CACHE if v == image.file_version else NO_CACHE)
    filename = image.original_filename if variant == "original" else None
    return FileResponse(path, headers=headers, filename=filename, content_disposition_type="inline",
                        media_type=MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream"))


@router.patch("/images/{image_id}", response_model=ImageOut)
def update_image(image_id: int, body: ImageUpdate, db: Session = Depends(get_db)) -> Image:
    image = get_image_or_404(db, image_id)
    became_done = body.status == ImageStatus.done and image.status != ImageStatus.done.value
    image.status = body.status.value
    db.commit()
    db.refresh(image)
    if became_done:
        maybe_retrain(db, image.project)  # project setting "retrain automatically"
    return image


@router.delete("/images/{image_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_image(image_id: int, db: Session = Depends(get_db)) -> Response:
    image = get_image_or_404(db, image_id)
    db.delete(image)
    db.commit()
    storage.delete_image_files(image)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
