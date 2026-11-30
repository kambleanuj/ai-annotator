"""Per-project detector: train it on the project's finished images, check progress.

See app/services/project_model.py for the why and how. With the project's
`auto_retrain` setting on, `maybe_retrain` (called when an image is marked done)
starts training by itself: first at MIN_IMAGES finished images, then every
RETRAIN_EVERY more, so auto-label keeps improving while the user works.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_project_or_404
from app.db.session import get_db
from app.models import Annotation, Image, ImageStatus, Label, Project
from app.services import project_model, storage

router = APIRouter(tags=["project model"])
logger = logging.getLogger(__name__)


class ProjectModelStatus(BaseModel):
    state: str  # none | training | ready | failed
    epoch: int | None = None
    epochs: int | None = None
    images: int | None = None  # finished images it was trained on
    names: list[str] | None = None  # label names it knows (in class order)
    map50: float | None = None  # on its own validation split (20 % of the images)
    map50_95: float | None = None
    error: str | None = None
    started: float | None = None
    finished: float | None = None
    done_images: int  # finished images available now
    min_images: int
    labels_changed: bool  # the project's labels differ from what the model learned
    trigger: str | None = None  # what started the last run: manual | auto
    auto_retrain: bool  # the project's setting
    next_auto_at: int | None  # finished-image count at which automatic training starts next (None: off)


def _labels(db: Session, project_id: int) -> list[Label]:
    return list(db.scalars(select(Label).where(Label.project_id == project_id).order_by(Label.position, Label.id)))


def _done_images(db: Session, project_id: int) -> list[Image]:
    q = select(Image).where(Image.project_id == project_id, Image.status == ImageStatus.done.value).order_by(Image.id)
    return list(db.scalars(q))


def _done_count(db: Session, project_id: int) -> int:
    return db.scalar(select(func.count(Image.id)).where(Image.project_id == project_id,
                                                        Image.status == ImageStatus.done.value)) or 0


def next_auto_at(project: Project, st: dict) -> int | None:
    """Finished-image count at which automatic (re)training starts next."""
    if not project.auto_retrain or project.annotation_mode == "manual":
        return None
    if st.get("state", "none") == "none":
        return project_model.MIN_IMAGES
    # After a run (ready, or failed): only once RETRAIN_EVERY more images are done,
    # so a failing run is not restarted on every click.
    return max(project_model.MIN_IMAGES, (st.get("images") or 0) + project_model.RETRAIN_EVERY)


@router.get("/projects/{project_id}/model", response_model=ProjectModelStatus)
def model_status(project_id: int, db: Session = Depends(get_db)) -> ProjectModelStatus:
    project = get_project_or_404(db, project_id)
    st = project_model.read_status(project_id)
    names = [lab.name for lab in _labels(db, project_id)]
    fields = {k: st.get(k) for k in ProjectModelStatus.model_fields if k in st}
    return ProjectModelStatus(**fields, done_images=_done_count(db, project_id), min_images=project_model.MIN_IMAGES,
                              labels_changed=bool(st.get("names")) and st.get("names") != names,
                              auto_retrain=project.auto_retrain, next_auto_at=next_auto_at(project, st))


def _start(db: Session, project_id: int, trigger: str) -> None:
    """Collect the finished images and launch training. Raises HTTPException."""
    labels = _labels(db, project_id)
    if not labels:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The project has no labels.")
    index = {lab.id: i for i, lab in enumerate(labels)}
    samples, ids = [], []
    for img in _done_images(db, project_id):
        ids.append(img.id)
        anns = db.scalars(select(Annotation).where(Annotation.image_id == img.id))
        samples.append(project_model.Sample(storage.working_path(img), img.width, img.height,
                                            [(index[a.label_id], a.x, a.y, a.w, a.h) for a in anns]))
    if not any(s.boxes for s in samples):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The finished images have no annotations.")
    try:
        project_model.start(project_id, samples, [lab.name for lab in labels], trigger=trigger, image_ids=ids)
    except (RuntimeError, ValueError) as e:
        raise HTTPException(status.HTTP_409_CONFLICT if isinstance(e, RuntimeError)
                            else status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e


@router.post("/projects/{project_id}/model/train", response_model=ProjectModelStatus)
def train_model(project_id: int, db: Session = Depends(get_db)) -> ProjectModelStatus:
    """Fine-tune a small detector on all images marked done (in the background)."""
    get_project_or_404(db, project_id)
    _start(db, project_id, "manual")
    return model_status(project_id, db)


def maybe_retrain(db: Session, project: Project) -> bool:
    """Start training by itself if the project's auto_retrain setting asks for it now.
    Never raises: marking an image done must not fail because of training."""
    st = project_model.read_status(project.id)
    target = next_auto_at(project, st)
    if target is None or st.get("state") == "training" or _done_count(db, project.id) < target:
        return False
    try:
        _start(db, project.id, "auto")
    except HTTPException as e:
        logger.info("Automatic training for project %d not started: %s", project.id, e.detail)
        return False
    logger.info("Automatic training started for project %d", project.id)
    return True
