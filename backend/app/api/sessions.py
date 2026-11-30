"""Interaction log endpoints: the editor reports sessions; CSV / summary for the evaluation."""

import re
import uuid

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import get_image_or_404, get_project_or_404
from app.db.session import get_db
from app.models import COUNTER_FIELDS, Image, WorkSession
from app.schemas import EffortSummary, WorkSessionIn, WorkSessionOut
from app.services import effort

router = APIRouter(tags=["interaction log"])


def _apply(row: WorkSession, body: WorkSessionIn) -> None:
    """Merge a report into the row.

    Reports carry running totals, so the same report can arrive twice, or an
    older one after a newer one (the final report on page close races the
    periodic one). Taking the maximum of each counter makes that harmless.
    """
    newer = body.wall_ms >= (row.wall_ms or 0)
    for f in COUNTER_FIELDS:
        setattr(row, f, max(getattr(row, f) or 0, getattr(body, f)))
    if newer:
        row.annotations_at_end = body.annotations_at_end


@router.put("/images/{image_id}/sessions/{session_id}", response_model=WorkSessionOut)
def report_session(
    image_id: int, session_id: uuid.UUID, body: WorkSessionIn, db: Session = Depends(get_db)
) -> WorkSession:
    """Create or update one editing session (idempotent)."""
    get_image_or_404(db, image_id)
    for attempt in range(2):
        row = db.get(WorkSession, session_id)
        if row is not None and row.image_id != image_id:
            raise HTTPException(status.HTTP_409_CONFLICT, "This session id belongs to another image.")
        if row is None:
            # Mode is fixed when the session starts.
            row = WorkSession(id=session_id, image_id=image_id, mode=body.mode.value,
                              **{f: 0 for f in COUNTER_FIELDS}, annotations_at_end=0)
            db.add(row)
        _apply(row, body)
        try:
            db.commit()
            break
        except IntegrityError:
            # Two first reports of the same session at once: the other one
            # inserted the row; retry as an update.
            db.rollback()
            if attempt == 1:
                raise
    db.refresh(row)
    return row


@router.get("/projects/{project_id}/sessions", response_model=list[WorkSessionOut])
def list_sessions(project_id: int, db: Session = Depends(get_db)) -> list[WorkSession]:
    get_project_or_404(db, project_id)
    q = (
        select(WorkSession)
        .join(Image, Image.id == WorkSession.image_id)
        .where(Image.project_id == project_id)
        .order_by(WorkSession.created_at, WorkSession.id)
    )
    return list(db.scalars(q))


@router.get("/projects/{project_id}/effort/summary", response_model=EffortSummary)
def effort_summary(project_id: int, db: Session = Depends(get_db)) -> EffortSummary:
    project = get_project_or_404(db, project_id)
    return effort.summarize(effort.image_rows(db, project))


def _csv_response(text: str, project_name: str, kind: str) -> Response:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", project_name).strip("_") or "project"
    return Response(
        content=text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe}_{kind}.csv"'},
    )


@router.get("/projects/{project_id}/sessions.csv")
def sessions_csv(project_id: int, db: Session = Depends(get_db)) -> Response:
    """Raw interaction log: one row per editing session."""
    project = get_project_or_404(db, project_id)
    return _csv_response(effort.to_csv(effort.session_rows(db, project), effort.SESSION_COLUMNS), project.name, "sessions")


@router.get("/projects/{project_id}/effort.csv")
def effort_csv(project_id: int, db: Session = Depends(get_db)) -> Response:
    """One row per image: summed effort + final annotations by source."""
    project = get_project_or_404(db, project_id)
    return _csv_response(effort.to_csv(effort.image_rows(db, project), effort.IMAGE_COLUMNS), project.name, "effort")
