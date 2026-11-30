"""Dataset export endpoints."""

import os
import re
import tempfile
from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, Depends, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import get_project_or_404
from app.config import get_settings
from app.db.session import get_db
from app.services.exporter import ExportFormat, collect, summarize, write_export

router = APIRouter(tags=["export"])


class ExportSummaryOut(BaseModel):
    images: int
    annotations: int
    boxes: int
    polygons: int
    labels: int


@router.get("/projects/{project_id}/export/summary", response_model=ExportSummaryOut)
def export_summary(project_id: int, only_done: bool = False, db: Session = Depends(get_db)) -> ExportSummaryOut:
    """What an export would contain (shown in the UI before downloading)."""
    project = get_project_or_404(db, project_id)
    return ExportSummaryOut(**summarize(collect(db, project, only_done)).__dict__)


@router.get("/projects/{project_id}/export")
def export_project(
    project_id: int,
    background: BackgroundTasks,
    format: ExportFormat = Query(..., description="coco | yolo_det | yolo_seg | voc"),
    only_done: bool = Query(False, description="Only images whose status is 'done'"),
    include_images: bool = Query(True, description="Include the image files in the zip"),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Download the dataset as a zip.

    The zip is written to a temporary file on disk (not memory, since datasets can
    be large), streamed to the client, then deleted.
    """
    project = get_project_or_404(db, project_id)
    data = collect(db, project, only_done)

    tmp_dir = get_settings().data_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(suffix=".zip", dir=tmp_dir)
    try:
        with os.fdopen(fd, "wb") as f:
            write_export(data, format, f, only_done, include_images)
    except Exception:
        os.unlink(path)
        raise
    background.add_task(os.unlink, path)  # runs after the response has been sent

    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", project.name).strip("_")[:50] or "project"
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    return FileResponse(path, media_type="application/zip", filename=f"{safe}_{format.value}_{stamp}.zip")
