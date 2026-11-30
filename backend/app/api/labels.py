"""Per-project label management: CRUD, reorder, import/export."""

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import JSONResponse, PlainTextResponse
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.api.deps import get_label_or_404, get_project_or_404
from app.db.session import get_db
from app.models import Annotation, Label
from app.schemas import LabelCreate, LabelImportResult, LabelOrder, LabelOut, LabelUpdate
from app.services.labels import (
    LabelFormatError,
    next_color,
    normalize_color,
    normalize_name,
    normalize_synonyms,
    parse_label_file,
)

router = APIRouter(tags=["labels"])


def _bad_request(msg: str) -> HTTPException:
    return HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, msg)


def _project_labels(db: Session, project_id: int) -> list[Label]:
    return list(db.scalars(select(Label).where(Label.project_id == project_id).order_by(Label.position, Label.id)))


def _check_name_free(db: Session, project_id: int, name: str, exclude_id: int | None = None) -> None:
    """Case-insensitive uniqueness, so "Car" and "car" can't both exist. Raises 409."""
    q = select(Label.name).where(Label.project_id == project_id, func.lower(Label.name) == name.lower())
    if exclude_id is not None:
        q = q.where(Label.id != exclude_id)
    existing = db.scalar(q)
    if existing is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, f'A label named "{existing}" already exists.')


@router.get("/projects/{project_id}/labels", response_model=list[LabelOut])
def list_labels(project_id: int, db: Session = Depends(get_db)) -> list[Label]:
    get_project_or_404(db, project_id)
    return _project_labels(db, project_id)


@router.post("/projects/{project_id}/labels", response_model=LabelOut, status_code=status.HTTP_201_CREATED)
def create_label(project_id: int, body: LabelCreate, db: Session = Depends(get_db)) -> Label:
    get_project_or_404(db, project_id)
    try:
        name = normalize_name(body.name)
        existing = _project_labels(db, project_id)
        color = normalize_color(body.color) if body.color else next_color([l.color for l in existing])
        synonyms = normalize_synonyms(body.synonyms, name)
    except ValueError as e:
        raise _bad_request(str(e)) from e
    _check_name_free(db, project_id, name)

    label = Label(project_id=project_id, name=name, color=color, synonyms=synonyms,
                  position=max((l.position for l in existing), default=-1) + 1)
    db.add(label)
    db.commit()
    db.refresh(label)
    return label


@router.patch("/labels/{label_id}", response_model=LabelOut)
def update_label(label_id: int, body: LabelUpdate, db: Session = Depends(get_db)) -> Label:
    label = get_label_or_404(db, label_id)
    try:
        if body.name is not None:
            name = normalize_name(body.name)
            _check_name_free(db, label.project_id, name, exclude_id=label.id)
            label.name = name
        if body.color is not None:
            label.color = normalize_color(body.color)
        if body.synonyms is not None:
            label.synonyms = normalize_synonyms(body.synonyms, label.name)
    except ValueError as e:
        raise _bad_request(str(e)) from e
    db.commit()
    db.refresh(label)
    return label


@router.delete("/labels/{label_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_label(
    label_id: int,
    force: bool = Query(False, description="Also delete the annotations that use this label"),
    db: Session = Depends(get_db),
) -> Response:
    """Delete a label. If annotations use it, answer 409 with the count unless
    `force=true`, so the UI can ask "delete N annotations too?" first."""
    label = get_label_or_404(db, label_id)
    used = db.scalar(select(func.count()).select_from(Annotation).where(Annotation.label_id == label.id)) or 0
    if used and not force:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f'Label "{label.name}" is used by {used} annotation(s). Delete them too?',
        )
    if used:
        db.execute(delete(Annotation).where(Annotation.label_id == label.id))
    db.delete(label)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.put("/projects/{project_id}/labels/order", response_model=list[LabelOut])
def reorder_labels(project_id: int, body: LabelOrder, db: Session = Depends(get_db)) -> list[Label]:
    """Set the order of all labels. Must contain every label id exactly once."""
    get_project_or_404(db, project_id)
    labels = {l.id: l for l in _project_labels(db, project_id)}
    if sorted(body.label_ids) != sorted(labels):
        raise _bad_request("label_ids must contain every label of the project exactly once.")
    for pos, lid in enumerate(body.label_ids):
        labels[lid].position = pos
    db.commit()
    return _project_labels(db, project_id)


@router.get("/projects/{project_id}/labels/export")
def export_labels(
    project_id: int,
    format: str = Query("json", pattern="^(json|txt)$"),
    db: Session = Depends(get_db),
) -> Response:
    """Download the label list. JSON keeps colors; TXT is one name per line."""
    project = get_project_or_404(db, project_id)
    labels = _project_labels(db, project_id)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in project.name)[:50] or "project"
    if format == "txt":
        return PlainTextResponse(
            "\n".join(l.name for l in labels) + "\n",
            headers={"Content-Disposition": f'attachment; filename="{safe}_labels.txt"'},
        )
    return JSONResponse(
        {"labels": [{"name": l.name, "color": l.color, "synonyms": l.synonyms} for l in labels]},
        headers={"Content-Disposition": f'attachment; filename="{safe}_labels.json"'},
    )


@router.post("/projects/{project_id}/labels/import", response_model=LabelImportResult)
async def import_labels(project_id: int, file: UploadFile = File(...), db: Session = Depends(get_db)) -> LabelImportResult:
    """Add labels from a JSON or text file. Existing names are skipped (merge)."""
    get_project_or_404(db, project_id)
    raw = await file.read(1_000_001)
    if len(raw) > 1_000_000:
        raise _bad_request("Label file is too large (max 1 MB).")
    try:
        entries = parse_label_file(raw.decode("utf-8-sig"))
    except UnicodeDecodeError as e:
        raise _bad_request("Label file must be UTF-8 text.") from e
    except LabelFormatError as e:
        raise _bad_request(str(e)) from e

    existing = _project_labels(db, project_id)
    taken = {l.name.lower() for l in existing}
    colors = [l.color for l in existing]
    position = max((l.position for l in existing), default=-1) + 1
    created: list[Label] = []
    skipped: list[str] = []

    for raw_name, raw_color, raw_synonyms in entries:
        try:
            name = normalize_name(raw_name)
            color = normalize_color(raw_color) if raw_color else next_color(colors)
            synonyms = normalize_synonyms(raw_synonyms, name)
        except ValueError:
            skipped.append(raw_name)
            continue
        if name.lower() in taken:
            skipped.append(name)
            continue
        label = Label(project_id=project_id, name=name, color=color, synonyms=synonyms, position=position)
        db.add(label)
        created.append(label)
        taken.add(name.lower())
        colors.append(color)
        position += 1

    db.commit()
    for l in created:
        db.refresh(l)
    return LabelImportResult(created=[LabelOut.model_validate(l) for l in created], skipped=skipped)
