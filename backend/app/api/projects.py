"""Project CRUD, including progress counts for the project list."""

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_project_or_404
from app.db.session import get_db
from app.models import Image, Label, Project
from app.schemas import ProjectCreate, ProjectOut, ProjectUpdate, StatusCounts
from app.services import project_model, storage

router = APIRouter(prefix="/projects", tags=["projects"])


def _status_counts(db: Session, project_ids: list[int]) -> dict[int, StatusCounts]:
    """{project_id: StatusCounts} using one GROUP BY query."""
    counts = {pid: StatusCounts() for pid in project_ids}
    if not project_ids:
        return counts
    rows = db.execute(
        select(Image.project_id, Image.status, func.count())
        .where(Image.project_id.in_(project_ids))
        .group_by(Image.project_id, Image.status)
    )
    for pid, st, n in rows:
        setattr(counts[pid], st, n)
    return counts


def _label_counts(db: Session, project_ids: list[int]) -> dict[int, int]:
    rows = db.execute(
        select(Label.project_id, func.count()).where(Label.project_id.in_(project_ids)).group_by(Label.project_id)
    )
    return dict(rows.all())


def _to_out(projects: list[Project], db: Session) -> list[ProjectOut]:
    ids = [p.id for p in projects]
    sc = _status_counts(db, ids)
    lc = _label_counts(db, ids) if ids else {}
    out = []
    for p in projects:
        c = sc[p.id]
        out.append(
            ProjectOut.model_validate(p).model_copy(
                update={
                    "status_counts": c,
                    "image_count": c.unlabeled + c.in_progress + c.done,
                    "label_count": lc.get(p.id, 0),
                }
            )
        )
    return out


@router.get("", response_model=list[ProjectOut])
def list_projects(db: Session = Depends(get_db)) -> list[ProjectOut]:
    projects = list(db.scalars(select(Project).order_by(Project.updated_at.desc(), Project.id.desc())))
    return _to_out(projects, db)


@router.post("", response_model=ProjectOut, status_code=status.HTTP_201_CREATED)
def create_project(body: ProjectCreate, db: Session = Depends(get_db)) -> ProjectOut:
    project = Project(name=body.name.strip(), description=(body.description or "").strip() or None)
    db.add(project)
    db.commit()
    db.refresh(project)
    return _to_out([project], db)[0]


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project_id: int, db: Session = Depends(get_db)) -> ProjectOut:
    return _to_out([get_project_or_404(db, project_id)], db)[0]


@router.patch("/{project_id}", response_model=ProjectOut)
def update_project(project_id: int, body: ProjectUpdate, db: Session = Depends(get_db)) -> ProjectOut:
    project = get_project_or_404(db, project_id)
    if body.name is not None:
        project.name = body.name.strip()
    if "description" in body.model_fields_set:
        project.description = (body.description or "").strip() or None
    if body.annotation_mode is not None:
        project.annotation_mode = body.annotation_mode.value
    if body.auto_retrain is not None:
        project.auto_retrain = body.auto_retrain
    db.commit()
    db.refresh(project)
    return _to_out([project], db)[0]


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(project_id: int, db: Session = Depends(get_db)) -> Response:
    """Delete the project, its labels, images (rows via DB cascade) and files."""
    project = get_project_or_404(db, project_id)
    db.delete(project)
    db.commit()
    storage.delete_project_files(project_id)
    project_model.delete(project_id)  # trained model + its dataset
    return Response(status_code=status.HTTP_204_NO_CONTENT)
