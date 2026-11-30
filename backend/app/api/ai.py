"""AI assistance endpoints: model status, SAM click-to-segment, auto-label."""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_image_or_404, get_project_or_404
from app.db.session import get_db
from app.models import AIStatus as AnnotationAIStatus
from app.models import Annotation, Image, ImageStatus, Label, SuggestionFeedback
from app.services import storage
from app.services.geometry import MIN_SIZE_PX
from app.services.detector import DetectorNotReady, DetectorService, get_detector_service, get_examples_service
from app.services.thresholds import learn_threshold
from app.services.sam import PromptError, SamNotReady, SamService, get_sam_service

router = APIRouter(tags=["ai"])


class ModelStatus(BaseModel):
    model: str
    device: str
    status: str  # not_loaded | loading | ready | error
    error: str | None
    examples: bool = False  # detector supports "find more like this" (visual examples)


class AIStatus(BaseModel):
    sam: ModelStatus
    detector: ModelStatus


class PrepareOut(BaseModel):
    cached: bool  # embedding was already in memory
    embed_ms: float | None  # time spent encoding the image (None if cached)


class SamPrompt(BaseModel):
    """Prompts in working-image pixel coordinates."""

    points: list[list[float]] = Field(default_factory=list, description="[[x, y], ...]")
    labels: list[int] = Field(default_factory=list, description="1 = object, 0 = background, one per point")
    box: list[float] | None = Field(default=None, min_length=4, max_length=4, description="[x1, y1, x2, y2]")


class SamOut(BaseModel):
    found: bool
    polygon: list[list[float]] | None  # simplified outline of the largest part
    bbox: list[float] | None  # [x, y, w, h] tight box of that part
    area: float | None  # mask area in pixels
    parts: int  # separate parts in the mask (only the largest is returned)
    score: float  # SAM's predicted IoU / quality score
    inference_ms: float
    embed_ms: float | None


def _key(image: Image) -> tuple[int, str]:
    # file_version guards against reused ids after a database reset.
    return (image.id, image.file_version)


def _unavailable(e: Exception) -> HTTPException:
    return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e))


def _require_assisted(image: Image) -> None:
    """Manual-mode projects are the no-AI baseline: refuse AI requests, not just hide the buttons."""
    if image.project.annotation_mode == "manual":
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "AI tools are switched off for this project (manual mode). Change it in the project settings.",
        )


def _status(svc: SamService | DetectorService) -> ModelStatus:
    return ModelStatus(model=svc.model_name, device=svc.device, status=svc.status, error=svc.error,
                       examples=isinstance(svc, DetectorService))


@router.get("/ai/status", response_model=AIStatus)
def ai_status(
    sam: SamService = Depends(get_sam_service), detector: DetectorService = Depends(get_detector_service)
) -> AIStatus:
    return AIStatus(sam=_status(sam), detector=_status(detector))


@router.post("/images/{image_id}/sam/prepare", response_model=PrepareOut)
def sam_prepare(image_id: int, db: Session = Depends(get_db), sam: SamService = Depends(get_sam_service)) -> PrepareOut:
    """Encode the image now (called when the editor opens and for the next image),
    so the first click is fast."""
    image = get_image_or_404(db, image_id)
    _require_assisted(image)
    try:
        cached, ms = sam.prepare(_key(image), storage.working_path(image))
    except SamNotReady as e:
        raise _unavailable(e) from e
    return PrepareOut(cached=cached, embed_ms=ms)


@router.post("/images/{image_id}/sam/predict", response_model=SamOut)
def sam_predict(
    image_id: int, body: SamPrompt, db: Session = Depends(get_db), sam: SamService = Depends(get_sam_service)
) -> SamOut:
    """Segment the object indicated by clicks and/or a box."""
    image = get_image_or_404(db, image_id)
    _require_assisted(image)
    try:
        p = sam.predict(_key(image), storage.working_path(image), image.width, image.height,
                        body.points, body.labels, body.box)
    except PromptError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e)) from e
    except SamNotReady as e:
        raise _unavailable(e) from e
    s = p.shape
    return SamOut(
        found=s is not None,
        polygon=s.polygon if s else None,
        bbox=list(s.bbox) if s else None,
        area=s.area if s else None,
        parts=s.parts if s else 0,
        score=round(p.score, 4),
        inference_ms=round(p.inference_ms, 1),
        embed_ms=round(p.embed_ms, 1) if p.embed_ms is not None else None,
    )


# ---------- auto-label (open-vocabulary detection) ----------

class AutoLabelIn(BaseModel):
    label_ids: list[int] | None = Field(
        default=None, description="Only search for these labels (default: all labels of the project)"
    )
    mode: str = Field(default="text", pattern="^(text|examples|project|combined)$",
                      description="text: label names (+ synonyms); examples: boxes already drawn in this project; "
                                  "project: the detector fine-tuned on this project's finished images; "
                                  "combined: the project model for labels it learned well, label names for the rest")
    tiles: bool = Field(default=False, description="Also search 4 zoomed-in tiles (small objects; ~5x slower)")
    background: bool | None = Field(
        default=None, description="Hidden common-object names, so e.g. a car is not forced into the label 'bus' "
                                  "(default: on when most labels are everyday object names)")


class Suggestion(BaseModel):
    label_id: int
    score: float
    bbox: list[float]  # [x, y, w, h] in image pixels
    polygon: list[list[float]] | None  # only if the detector also predicts masks


class AutoLabelOut(BaseModel):
    model: str
    mode: str
    suggestions: list[Suggestion]  # sorted by score, all >= 0.01 (filter with a threshold in the UI)
    inference_ms: float
    encode_ms: float | None  # time spent encoding label names / examples (None if reused)
    examples_used: dict[int, int] = {}  # label id -> number of example boxes (mode "examples")
    label_sources: dict[int, str] = {}  # label id -> "project" | "names" (mode "combined")
    background: bool = False  # hidden common-object names were used


EXAMPLES_PER_LABEL = 5
_example_cache: dict[tuple, object] = {}  # example annotation ids -> embeddings (small, per process)


def _examples(db: Session, image: Image, labels: list[Label]) -> dict[int, list[tuple]]:
    """Up to EXAMPLES_PER_LABEL boxes per label from OTHER images of the project:
    finished images first, newest first; never rejected AI suggestions."""
    out: dict[int, list[tuple]] = {}
    for idx, lab in enumerate(labels):
        rows = db.execute(
            select(Annotation, Image)
            .join(Image, Annotation.image_id == Image.id)
            .where(Annotation.label_id == lab.id, Annotation.image_id != image.id,
                   (Annotation.ai_status.is_(None)) | (Annotation.ai_status != AnnotationAIStatus.rejected.value),
                   Annotation.w >= MIN_SIZE_PX, Annotation.h >= MIN_SIZE_PX)
            .order_by((Image.status == ImageStatus.done.value).desc(), Annotation.updated_at.desc())
            .limit(EXAMPLES_PER_LABEL)
        ).all()
        if rows:
            out[idx] = [(a.id, storage.working_path(img), [a.x, a.y, a.x + a.w, a.y + a.h]) for a, img in rows]
    return out


def examples_service() -> DetectorService:
    """Indirection so tests can replace the (lazily loaded) YOLOE service."""
    svc = get_examples_service()
    if svc.status != "ready":
        raise DetectorNotReady(f"'Find more like this' model failed to load: {svc.error}")
    return svc


@router.post("/images/{image_id}/autolabel", response_model=AutoLabelOut)
def autolabel(
    image_id: int,
    body: AutoLabelIn | None = None,
    db: Session = Depends(get_db),
    detector: DetectorService = Depends(get_detector_service),
) -> AutoLabelOut:
    """Detect objects using the project's own labels: their NAMES (and synonyms) as
    text prompts, or ("examples") boxes the user already drew in other images.

    Nothing is saved: the editor shows the results as suggestions to accept or reject.
    """
    body = body or AutoLabelIn()
    image = get_image_or_404(db, image_id)
    _require_assisted(image)
    q = select(Label).where(Label.project_id == image.project_id).order_by(Label.position, Label.id)
    labels = list(db.scalars(q))
    if body.label_ids is not None:
        wanted = set(body.label_ids)
        labels = [lab for lab in labels if lab.id in wanted]
    if not labels:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The project has no labels to search for.")
    names = [lab.name for lab in labels]
    if body.mode == "project":
        return _project_autolabel(image, labels)
    if body.mode == "combined":
        return _combined_autolabel(image, labels, detector, body.tiles, _background(body, names))
    embeddings, used, encode_extra = None, {}, None
    try:
        if body.mode == "examples":
            ex = _examples(db, image, labels)
            if not ex:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                    "No examples yet: annotate a few objects in other images of this project first.")
            # Only labels that have examples can be searched this way.
            labels = [labels[i] for i in sorted(ex)]
            ex = {k: ex[i] for k, i in enumerate(sorted(ex))}
            names = [lab.name for lab in labels]
            used = {labels[i].id: len(v) for i, v in ex.items()}
            detector = examples_service()  # YOLOE, loaded on first use
            key = (detector.model_name, tuple(names), tuple(a for v in ex.values() for a, _, _ in v))
            if key not in _example_cache:
                import time

                t0 = time.perf_counter()
                _example_cache.clear()  # keep only the latest set (one project at a time)
                _example_cache[key] = detector.example_embeddings(
                    names, {i: [(p, b) for _, p, b in v] for i, v in ex.items()})
                encode_extra = (time.perf_counter() - t0) * 1000
            embeddings = _example_cache[key]
        bg = body.mode == "text" and _background(body, names)
        run = detector.detect(storage.working_path(image), names, synonyms=[lab.synonyms for lab in labels],
                              tiles=body.tiles, embeddings=embeddings, background=bg)
    except DetectorNotReady as e:
        raise _unavailable(e) from e
    encode = encode_extra if encode_extra is not None else run.encode_ms
    return AutoLabelOut(
        model=detector.model_name,
        mode=body.mode,
        suggestions=[
            Suggestion(label_id=labels[d.class_index].id, score=round(d.score, 4), bbox=list(d.box), polygon=d.polygon)
            for d in run.detections
            # Detections below the minimum annotation size could never be saved.
            if d.box[2] >= MIN_SIZE_PX and d.box[3] >= MIN_SIZE_PX
        ],
        inference_ms=round(run.inference_ms, 1),
        encode_ms=round(encode, 1) if encode is not None else None,
        examples_used=used,
        background=bg,
    )


def _ready_project_model(image: Image) -> dict:
    from app.services import project_model

    st = project_model.read_status(image.project_id)
    if st.get("state") != "ready":
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            "No trained project model yet (project → Settings → Train project model).")
    return st


def _project_suggestions(image: Image, labels: list[Label], st: dict) -> tuple[list[Suggestion], float]:
    """Suggestions of the project's fine-tuned detector for `labels` (classes matched by name), and its time."""
    import time

    from app.services import project_model

    by_name = {lab.name: lab for lab in labels}
    trained = st.get("names") or []
    t0 = time.perf_counter()
    dets = project_model.detect(image.project_id, storage.working_path(image))
    ms = (time.perf_counter() - t0) * 1000
    out = [
        Suggestion(label_id=by_name[trained[c]].id, score=round(sc, 4), bbox=list(box), polygon=None)
        for c, sc, box in dets
        if c < len(trained) and trained[c] in by_name and box[2] >= MIN_SIZE_PX and box[3] >= MIN_SIZE_PX
    ]
    return out, ms


def _project_autolabel(image: Image, labels: list[Label]) -> AutoLabelOut:
    """Suggestions from the project's own fine-tuned detector only."""
    st = _ready_project_model(image)
    out, ms = _project_suggestions(image, labels, st)
    return AutoLabelOut(model=f"project model ({st.get('images')} images)", mode="project", suggestions=out,
                        inference_ms=round(ms, 1), encode_ms=None)


def _background(body: AutoLabelIn, names: list[str]) -> bool:
    from app.services.detector import everyday_labels

    return everyday_labels(names) if body.background is None else body.background


def _combined_autolabel(image: Image, labels: list[Label], detector: DetectorService, tiles: bool,
                        background: bool = False) -> AutoLabelOut:
    """Each label from the detector that suits it: the project model for labels it
    was trained on with enough boxes (project_model.CLASS_MIN_BOXES), the label
    names (open-vocabulary detector, with synonyms) for rare or new labels.
    Rule chosen by eval/combined_eval.py (docs/DECISIONS.md, "Phase 9c")."""
    from app.services import project_model

    st = _ready_project_model(image)
    use = project_model.project_classes(st, [lab.name for lab in labels])
    mine = [lab for lab in labels if lab.name in use]
    rest = [lab for lab in labels if lab.name not in use]
    out, ms = _project_suggestions(image, mine, st) if mine else ([], 0.0)
    encode = None
    if rest:
        try:
            run = detector.detect(storage.working_path(image), [lab.name for lab in rest],
                                  synonyms=[lab.synonyms for lab in rest], tiles=tiles, background=background)
        except DetectorNotReady as e:
            raise _unavailable(e) from e
        ms += run.inference_ms
        encode = run.encode_ms
        out += [Suggestion(label_id=rest[d.class_index].id, score=round(d.score, 4), bbox=list(d.box),
                           polygon=d.polygon)
                for d in run.detections if d.box[2] >= MIN_SIZE_PX and d.box[3] >= MIN_SIZE_PX]
    out.sort(key=lambda s: -s.score)
    return AutoLabelOut(
        model=f"project model for {len(mine)} label(s), names for {len(rest)}", mode="combined", suggestions=out,
        inference_ms=round(ms, 1), encode_ms=round(encode, 1) if encode is not None else None,
        label_sources={lab.id: ("project" if lab in mine else "names") for lab in labels},
        background=background and bool(rest),
    )


# ---------- learned per-label thresholds ----------

class FeedbackItem(BaseModel):
    label_id: int
    score: float = Field(ge=0, le=1)
    accepted: bool


class FeedbackIn(BaseModel):
    items: list[FeedbackItem] = Field(max_length=500)


class LabelThreshold(BaseModel):
    label_id: int
    decisions: int
    accepted: int
    threshold: float | None  # None: not enough decisions yet (use the slider)


@router.post("/images/{image_id}/autolabel/feedback", status_code=status.HTTP_204_NO_CONTENT)
def autolabel_feedback(image_id: int, body: FeedbackIn, db: Session = Depends(get_db)) -> None:
    """Record accept / reject decisions on suggestions (for learned thresholds)."""
    image = get_image_or_404(db, image_id)
    valid = set(db.scalars(select(Label.id).where(Label.project_id == image.project_id)))
    for it in body.items:
        if it.label_id not in valid:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Label does not belong to this project.")
        db.add(SuggestionFeedback(label_id=it.label_id, image_id=image.id, score=it.score, accepted=it.accepted))
    db.commit()


@router.get("/projects/{project_id}/autolabel/thresholds", response_model=list[LabelThreshold])
def autolabel_thresholds(project_id: int, db: Session = Depends(get_db)) -> list[LabelThreshold]:
    """Per-label threshold learned from accept/reject history (needs >= MIN_DECISIONS decisions)."""
    get_project_or_404(db, project_id)
    labels = list(db.scalars(select(Label).where(Label.project_id == project_id).order_by(Label.position)))
    out = []
    for lab in labels:
        rows = db.execute(select(SuggestionFeedback.score, SuggestionFeedback.accepted)
                          .where(SuggestionFeedback.label_id == lab.id)).all()
        scores, acc = [r[0] for r in rows], [bool(r[1]) for r in rows]
        out.append(LabelThreshold(label_id=lab.id, decisions=len(rows), accepted=sum(acc),
                                  threshold=learn_threshold(scores, acc)))
    return out
