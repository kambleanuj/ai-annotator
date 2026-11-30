"""Smart tools beyond drawing: text search, near-duplicates, label suggestion,
"label this one next" and the mistake finder.

Search and near-duplicates only organise images, so they also work in manual
mode; the other three help annotate and are switched off there (the no-AI
baseline of the user test).
"""

from __future__ import annotations

import logging
import random
from collections import OrderedDict

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_image_or_404, get_project_or_404
from app.db.session import get_db
from app.models import Annotation, Image, ImageStatus, Label, Project
from app.schemas import ImageOut
from app.services import clip_embed, label_check, label_suggest, next_image, project_model, storage

router = APIRouter(tags=["smart tools"])
logger = logging.getLogger(__name__)

# Near-duplicates: CLIP cosine similarity at or above this. Chosen with
# eval/clip_eval.py (eval/results/near_duplicate_thresholds.csv): at 0.92 no false
# pair among different COCO / TACO photos and 6 among ~4,600 pairs of screenshots of
# one game, while 18-25 % of heavily edited copies (half size, JPEG quality 40, 5 %
# crop, brighter) are still found; lighter edits score higher. The UI offers
# stricter (0.96) and looser (0.88) settings (docs/DECISIONS.md, "Phase 9e").
DUP_THRESHOLD = 0.92
SEARCH_LIMIT = 60


def _images(db: Session, project_id: int, statuses: set[str] | None = None) -> list[Image]:
    q = select(Image).where(Image.project_id == project_id)
    if statuses:
        q = q.where(Image.status.in_(statuses))
    return list(db.scalars(q.order_by(Image.id)))


def _labels(db: Session, project_id: int) -> list[Label]:
    return list(db.scalars(select(Label).where(Label.project_id == project_id).order_by(Label.position, Label.id)))


def _embed(project_id: int, images: list[Image]) -> np.ndarray:
    return clip_embed.image_embeddings(project_id, [(i.id, i.file_version, storage.working_path(i)) for i in images])


def _require_assisted(project: Project) -> None:
    if project.annotation_mode == "manual":
        raise HTTPException(status.HTTP_403_FORBIDDEN,
                            "AI tools are switched off for this project (manual mode). Change it in the project settings.")


# ---------- text search and near-duplicates ----------

class SearchHit(BaseModel):
    image: ImageOut
    score: float  # CLIP cosine similarity (higher = better match)


class SearchOut(BaseModel):
    query: str
    hits: list[SearchHit]
    images: int


@router.get("/projects/{project_id}/search", response_model=SearchOut)
def search_images(project_id: int, q: str = Query(..., min_length=1, max_length=200),
                  limit: int = Query(SEARCH_LIMIT, ge=1, le=500), db: Session = Depends(get_db)) -> SearchOut:
    """Images ranked by how well they match a text ("beach", "a red car at night")."""
    get_project_or_404(db, project_id)
    images = _images(db, project_id)
    if not images:
        return SearchOut(query=q, hits=[], images=0)
    emb = _embed(project_id, images)
    t = clip_embed.label_text_embeddings(clip_embed.get_clip(), [(q, [])])[0]
    sims = emb @ t
    order = np.argsort(-sims)[:limit]
    return SearchOut(query=q, images=len(images),
                     hits=[SearchHit(image=ImageOut.model_validate(images[i]), score=round(float(sims[i]), 4))
                           for i in order])


class DuplicatePair(BaseModel):
    a: ImageOut
    b: ImageOut
    similarity: float


class DuplicatesOut(BaseModel):
    pairs: list[DuplicatePair]
    threshold: float
    images: int


@router.get("/projects/{project_id}/duplicates", response_model=DuplicatesOut)
def near_duplicates(project_id: int, threshold: float = Query(DUP_THRESHOLD, ge=0.5, le=1.0),
                    db: Session = Depends(get_db)) -> DuplicatesOut:
    """Pairs of images that look almost the same (exact copies are already refused at upload)."""
    get_project_or_404(db, project_id)
    images = _images(db, project_id)
    if len(images) < 2:
        return DuplicatesOut(pairs=[], threshold=threshold, images=len(images))
    emb = _embed(project_id, images)
    sims = emb @ emb.T
    a_idx, b_idx = np.where(np.triu(sims, 1) >= threshold)
    pairs = sorted(zip(a_idx.tolist(), b_idx.tolist()), key=lambda p: -sims[p])[:200]
    return DuplicatesOut(threshold=threshold, images=len(images), pairs=[
        DuplicatePair(a=ImageOut.model_validate(images[i]), b=ImageOut.model_validate(images[j]),
                      similarity=round(float(sims[i, j]), 4)) for i, j in pairs])


# ---------- label suggestion ----------

class SuggestLabelIn(BaseModel):
    box: list[float] = Field(min_length=4, max_length=4, description="[x, y, w, h] in working-image pixels")


class LabelGuess(BaseModel):
    label_id: int
    probability: float


class SuggestLabelOut(BaseModel):
    suggestions: list[LabelGuess]  # most likely first (top 3)
    examples: int  # the project's own boxes it compared with (0: label names only)
    mode: str = "names"  # what it relied on, chosen per project: names | both | examples


_crop_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
_CROP_CACHE_SIZE = 5000


def _example_embeddings(db: Session, image: Image, labels: list[Label]) -> tuple[np.ndarray, np.ndarray]:
    """CLIP embeddings of the project's own boxes (up to MAX_EXAMPLES most recent per
    label, other images only), cached in memory."""
    from PIL import Image as PILImage

    index = {lab.id: k for k, lab in enumerate(labels)}
    rows = []
    for lab in labels:
        q = (select(Annotation, Image).join(Image, Annotation.image_id == Image.id)
             .where(Annotation.label_id == lab.id, Image.id != image.id)
             .order_by(Annotation.updated_at.desc()).limit(label_suggest.MAX_EXAMPLES))
        rows += list(db.execute(q).all())
    embs, labs, todo = [], [], {}
    for ann, img in rows:
        key = (str(ann.id), img.file_version, round(ann.x, 1), round(ann.y, 1), round(ann.w, 1), round(ann.h, 1))
        labs.append(index[ann.label_id])
        if key in _crop_cache:
            _crop_cache.move_to_end(key)
            embs.append(_crop_cache[key])
        else:
            embs.append(None)
            todo.setdefault(img.id, (img, []))[1].append((len(embs) - 1, key, (ann.x, ann.y, ann.w, ann.h)))
    clip = clip_embed.get_clip()
    for img, items in todo.values():
        with PILImage.open(storage.working_path(img)) as pic:
            pic = pic.convert("RGB")
            crops = [clip_embed.crop(pic, box) for _, _, box in items]
        for (k, key, _), e in zip(items, clip.embed_pil(crops)):
            embs[k] = e
            _crop_cache[key] = e
    while len(_crop_cache) > _CROP_CACHE_SIZE:
        _crop_cache.popitem(last=False)
    if not embs:
        return np.zeros((0, 512), dtype=np.float32), np.zeros(0, dtype=int)
    return np.stack(embs), np.array(labs)


@router.post("/images/{image_id}/suggest-label", response_model=SuggestLabelOut)
def suggest_label(image_id: int, body: SuggestLabelIn, db: Session = Depends(get_db)) -> SuggestLabelOut:
    """Most likely labels for a box: CLIP compares the crop with the label names
    and with the project's own boxes of each label."""
    from PIL import Image as PILImage

    image = get_image_or_404(db, image_id)
    _require_assisted(image.project)
    labels = _labels(db, image.project_id)
    if not labels:
        return SuggestLabelOut(suggestions=[], examples=0, mode="names")
    x, y, w, h = body.box
    if w < 2 or h < 2:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The box is too small.")
    clip = clip_embed.get_clip()
    with PILImage.open(storage.working_path(image)) as pic:
        q = clip.embed_pil([clip_embed.crop(pic.convert("RGB"), (x, y, w, h))])[0]
    text = clip_embed.label_text_embeddings(clip, [(lab.name, lab.synonyms) for lab in labels])
    ex, ex_lab = _example_embeddings(db, image, labels)
    p, alpha = label_suggest.suggest(q, text, ex, ex_lab)
    top = np.argsort(-p)[:3]
    mode = "names" if alpha == 0 or not len(ex) else "examples" if alpha == label_suggest.EXAMPLES_ONLY else "both"
    return SuggestLabelOut(examples=len(ex), mode=mode,
                           suggestions=[LabelGuess(label_id=labels[k].id, probability=round(float(p[k]), 4)) for k in top])


# ---------- project-model predictions (cached) ----------

_pred_cache: OrderedDict[tuple, list] = OrderedDict()
_PRED_CACHE_SIZE = 20000


def _predictions(project_id: int, image: Image) -> list[tuple[int, float, tuple]]:
    """Project-model detections (class index, score, box) at a low threshold, cached
    until the model is retrained."""
    key = (project_id, image.id, image.file_version, project_model.weights_path(project_id).stat().st_mtime)
    if key not in _pred_cache:
        _pred_cache[key] = project_model.detect(project_id, storage.working_path(image), conf=0.05)
        while len(_pred_cache) > _PRED_CACHE_SIZE:
            _pred_cache.popitem(last=False)
    return _pred_cache[key]


def _ready_model(project_id: int) -> dict | None:
    st = project_model.read_status(project_id)
    return st if st.get("state") == "ready" and project_model.weights_path(project_id).exists() else None


# ---------- "label this one next" ----------

class NextImageOut(BaseModel):
    image_id: int | None  # None: every image is done
    remaining: int  # images not done yet
    diversity: float | None = None  # 1 - similarity to the closest finished image
    uncertainty: float | None = None  # sum over the project model's detections of 1 - |2s - 1|
    model_used: bool = False  # the project model's uncertainty was part of the choice
    random_pick: bool = False  # a random image (every second pick after MIX_AFTER finished images)
    reason: str


@router.get("/projects/{project_id}/next-image", response_model=NextImageOut)
def suggest_next_image(project_id: int, current: int | None = Query(None, description="image to skip"),
                       db: Session = Depends(get_db)) -> NextImageOut:
    """The unfinished image that should help the project model most (active learning)."""
    project = get_project_or_404(db, project_id)
    _require_assisted(project)
    todo = [i for i in _images(db, project_id) if i.status != ImageStatus.done.value and i.id != current]
    if not todo:
        return NextImageOut(image_id=None, remaining=0, reason="Every image is done.")
    done = _images(db, project_id, {ImageStatus.done.value})
    emb = _embed(project_id, todo + done)
    cand, lab = emb[:len(todo)], emb[len(todo):]
    unc = None
    if _ready_model(project_id):
        unc = np.array([next_image.uncertainty([s for _, s, _ in _predictions(project_id, i)]) for i in todo])
    [(k, _, div, u, lucky)] = next_image.rank(cand, lab, unc, 1, rng=random.Random())
    if lucky:
        reason = (f"A random unfinished image: after {next_image.MIX_AFTER} finished images every second "
                  "suggestion is random, so the model also sees ordinary images, not only unusual ones.")
    elif not done:
        reason = "No finished images yet: the image most unlike the others."
    elif unc is None:
        reason = "Least like the images you have finished (train the project model to also use its uncertainty)."
    else:
        reason = "The project model is unsure here, and it is unlike the images you have finished."
    return NextImageOut(image_id=todo[k].id, remaining=len(todo), diversity=round(div, 4),
                        uncertainty=round(u, 4) if unc is not None else None,
                        model_used=unc is not None and not lucky, random_pick=lucky, reason=reason)


# ---------- mistake finder ----------

class IssueOut(BaseModel):
    image_id: int
    kind: str  # missed | wrong_label | loose_box
    score: float  # the project model's confidence
    annotation_id: str | None  # the annotation concerned (None for "missed")
    label_id: int | None  # the annotation's label
    suggested_label_id: int  # the label the model sees
    box: list[float]  # the model's box [x, y, w, h]
    iou: float | None = None
    in_training: bool  # the model was trained on this image (it may have learnt the mistake)


class CheckOut(BaseModel):
    issues: list[IssueOut]
    checked_images: int
    checked_labels: list[int]  # labels the model knows well enough to judge
    model_images: int | None
    min_score: float


def _issues_for(db: Session, image: Image, st: dict, labels: list[Label], min_score: float) -> list[IssueOut]:
    trained = st.get("names") or []
    use = project_model.project_classes(st, [lab.name for lab in labels])
    by_name = {lab.name: lab for lab in labels}
    cls_of_label = {by_name[n].id: trained.index(n) for n in use}
    anns = list(db.scalars(select(Annotation).where(Annotation.image_id == image.id)))
    judged = [(cls_of_label.get(a.label_id, -1), (a.x, a.y, a.w, a.h)) for a in anns]
    checked = {trained.index(n) for n in use}
    preds = [p for p in _predictions(image.project_id, image) if p[0] < len(trained)]
    in_training = image.id in set(st.get("image_ids") or [])
    out = []
    for i in label_check.find_issues(judged, preds, checked=checked, min_score=min_score):
        ann = anns[i.annotation] if i.annotation is not None else None
        out.append(IssueOut(image_id=image.id, kind=i.kind, score=round(i.score, 4),
                            annotation_id=str(ann.id) if ann else None, label_id=ann.label_id if ann else None,
                            suggested_label_id=by_name[trained[i.cls]].id, box=[round(v, 2) for v in i.box],
                            iou=i.iou, in_training=in_training))
    return out


def _model_for_check(project: Project) -> dict:
    _require_assisted(project)
    st = _ready_model(project.id)
    if not st:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            "The mistake finder needs a trained project model (Settings → Project model).")
    return st


@router.get("/projects/{project_id}/check-labels", response_model=CheckOut)
def check_labels(project_id: int, min_score: float = Query(label_check.MIN_SCORE, ge=0.05, le=1.0),
                 db: Session = Depends(get_db)) -> CheckOut:
    """Likely mistakes in the finished images, most confident first."""
    project = get_project_or_404(db, project_id)
    st = _model_for_check(project)
    labels = _labels(db, project_id)
    done = _images(db, project_id, {ImageStatus.done.value})
    issues = [i for img in done for i in _issues_for(db, img, st, labels, min_score)]
    issues.sort(key=lambda i: -i.score)
    use = project_model.project_classes(st, [lab.name for lab in labels])
    return CheckOut(issues=issues, checked_images=len(done), checked_labels=[lab.id for lab in labels if lab.name in use],
                    model_images=st.get("images"), min_score=min_score)


@router.get("/images/{image_id}/issues", response_model=list[IssueOut])
def image_issues(image_id: int, min_score: float = Query(label_check.MIN_SCORE, ge=0.05, le=1.0),
                 db: Session = Depends(get_db)) -> list[IssueOut]:
    """Likely mistakes in one image's saved annotations."""
    image = get_image_or_404(db, image_id)
    st = _model_for_check(image.project)
    return _issues_for(db, image, st, _labels(db, image.project_id), min_score)
