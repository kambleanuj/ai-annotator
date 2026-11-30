"""Auto-label: open-vocabulary detection with the project's own label names.

The detector (YOLO-World v2 by default, or YOLOE) turns each label NAME into a
text embedding with a CLIP-style text encoder, and finds image regions that
match it. So it works for whatever classes the user defined, with no training
and no class list in our code: the only class names it ever sees come from the
project's labels.

Performance:
- Model loaded once at startup (background thread), one lock for inference.
- Encoding the label names is the slow part (~2 s for YOLO-World if CLIP is
  reloaded each time). We keep the text encoder loaded and only re-encode when
  the project's label list changes (remembered per label tuple).

Results are returned with a low score floor (0.01); the editor's confidence
slider filters them instantly without running the model again.
"""

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.config import get_settings
from app.services.ai_runtime import configure_runtime, pick_device, resolve_weights
from app.services.sam import load_bgr

logger = logging.getLogger(__name__)

SCORE_FLOOR = 0.01  # lowest score returned; the UI slider (default 0.05) filters above this
MAX_DETECTIONS = 100
POLYGON_TOLERANCE = 0.004  # same relative simplification as SAM polygons
MERGE_IOU = 0.6  # same-class boxes overlapping more than this are one object
GROUP_AREA = 0.5  # a box this large (fraction of the image) may be a "group box"
TILE_FRACTION = 0.6  # tile side as a fraction of the image side (2 x 2 tiles, 20 % overlap)

# "Background names": common everyday objects added as hidden extra prompts.
# An open-vocabulary detector must pick one of the names it is given, so with
# only "person, bus" a car becomes a "bus". With "car" among the hidden names
# the car matches "car" and that box is dropped (never shown). Names that
# overlap the project's own labels/synonyms are left out, so they never compete
# with a real label. Our own list of generic object words (not a dataset's
# class list); eval/distractor_eval.py measures the effect (docs/DECISIONS.md).
BACKGROUND_NAMES = (
    "person", "car", "truck", "bus", "van", "motorcycle", "bicycle", "train", "boat", "airplane",
    "traffic light", "street lamp", "traffic sign", "bench", "chair", "table", "sofa", "bed", "lamp",
    "television", "laptop", "mobile phone", "keyboard", "book", "bottle", "cup", "bowl", "plate", "bag",
    "backpack", "box", "shoe", "hat", "dog", "cat", "bird", "horse", "cow", "sheep", "tree", "potted plant",
    "flower", "window", "door", "clock", "umbrella", "ball", "toy", "food", "fruit",
)
BACKGROUND_IOU = 0.5  # a hidden-name box overlapping a label box this much, with a higher score, removes it


class DetectorNotReady(RuntimeError):
    """Model still loading or failed to load (message is shown to the user)."""


@dataclass
class Detection:
    class_index: int  # index into the class-name list that was passed in
    score: float
    box: tuple[float, float, float, float]  # x, y, w, h in image pixels
    polygon: list[list[float]] | None  # only for models that also predict masks (YOLOE)


@dataclass
class DetectionRun:
    detections: list[Detection]
    inference_ms: float
    encode_ms: float | None  # time spent encoding label names (None if reused)


def _simplify(points: np.ndarray) -> list[list[float]] | None:
    if len(points) < 3:
        return None
    x, y, w, h = cv2.boundingRect(points.astype(np.float32))
    eps = max(1.0, POLYGON_TOLERANCE * float(np.hypot(w, h)))
    approx = cv2.approxPolyDP(points.astype(np.float32).reshape(-1, 1, 2), eps, True)[:, 0, :]
    if len(approx) < 3:
        return None
    return [[round(float(px), 2), round(float(py), 2)] for px, py in approx]


class DetectorService:
    def __init__(self, model_name: str, imgsz: int, text: bool = True) -> None:
        self.model_name = model_name
        self.imgsz = imgsz
        self.text = text  # False: visual examples only (no text encoder is ever loaded)
        self.device = "?"
        self.status = "not_loaded"  # not_loaded | loading | ready | error
        self.error: str | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._model = None
        self._classes: tuple[str, ...] | None = None  # label names currently encoded

    @property
    def is_yoloe(self) -> bool:
        return self.model_name.startswith("yoloe")

    def load(self) -> None:
        self.status = "loading"
        try:
            configure_runtime()
            from ultralytics import YOLOE, YOLOWorld

            weights = resolve_weights(self.model_name)
            self.device = pick_device()
            t0 = time.perf_counter()
            self._model = (YOLOE if self.is_yoloe else YOLOWorld)(str(weights))
            self._model.to(self.device)
            # Warm-up: load the text encoder now (≈3 s for CLIP) instead of on the
            # user's first auto-label click. The real label names replace this.
            if self.text:
                self._set_classes(("object",))
            self.status = "ready"
            logger.info("Detector %s ready on %s in %.1fs", self.model_name, self.device, time.perf_counter() - t0)
        except Exception as e:
            logger.exception("Loading the detector failed")
            self.status, self.error = "error", f"{type(e).__name__}: {e}"
        finally:
            self._ready.set()

    def _wait_ready(self, timeout: float = 180) -> None:
        if self.status == "not_loaded":
            raise DetectorNotReady("Auto-label model is not loaded.")
        if not self._ready.wait(timeout):
            raise DetectorNotReady("Auto-label model is still loading, try again shortly.")
        if self.status != "ready":
            raise DetectorNotReady(f"Auto-label model failed to load: {self.error}")

    def _set_classes(self, names: tuple[str, ...]) -> float | None:
        """Encode the label names as text prompts (only if they changed). Returns ms spent."""
        if names == self._classes:
            return None
        t0 = time.perf_counter()
        if self.is_yoloe:
            self._model.set_classes(list(names))
        else:
            # Same as YOLOWorld.set_classes, but keeps the CLIP text encoder in
            # memory (cache_clip_model=True) instead of reloading it every time.
            self._model.model.set_classes(list(names), cache_clip_model=True)
            self._model.model.names = list(names)
            self._model.predictor = None  # predictor caches class names; rebuild it
        self._classes = names
        return (time.perf_counter() - t0) * 1000

    def _predict(self, img: np.ndarray, conf: float, max_det: int) -> list[tuple]:
        """One forward pass on an RGB/BGR array. Returns (x1, y1, x2, y2, score, prompt index, polygon|None)."""
        r = self._model.predict(img, imgsz=self.imgsz, conf=conf, max_det=max_det, device=self.device, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        scores = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
        classes = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros(0, int)
        polygons = r.masks.xy if getattr(r, "masks", None) is not None else None
        return [(*map(float, b), float(sc), int(c), np.asarray(polygons[k]) if polygons is not None else None)
                for k, (b, sc, c) in enumerate(zip(boxes, scores, classes))]

    def _predict_tiled(self, img: np.ndarray, conf: float, max_det: int) -> list[tuple]:
        """Full image + a 2 x 2 grid of overlapping tiles (each resized to imgsz, i.e.
        zoomed in): small objects become big enough to detect. ~5x the time."""
        h, w = img.shape[:2]
        raw = self._predict(img, conf, max_det)
        th, tw = int(h * TILE_FRACTION), int(w * TILE_FRACTION)
        for y0 in (0, h - th):
            for x0 in (0, w - tw):
                for x1, y1, x2, y2, sc, c, poly in self._predict(np.ascontiguousarray(img[y0:y0 + th, x0:x0 + tw]), conf, max_det):
                    # Drop boxes cut by an inner tile edge: the neighbouring tile or the full pass has them whole.
                    cut = (x1 <= 1 and x0 > 0) or (y1 <= 1 and y0 > 0) or (x2 >= tw - 1 and x0 + tw < w) or (y2 >= th - 1 and y0 + th < h)
                    if not cut:
                        raw.append((x1 + x0, y1 + y0, x2 + x0, y2 + y0, sc, c,
                                    poly + np.array([x0, y0]) if poly is not None else None))
        return raw

    def detect(
        self,
        path: Path,
        class_names: list[str],
        conf: float = SCORE_FLOOR,
        max_det: int = MAX_DETECTIONS,
        synonyms: list[list[str]] | None = None,
        tiles: bool = False,
        embeddings=None,
        background: bool = False,
    ) -> DetectionRun:
        """Detect objects of the given classes in the image at `path` (working image).

        `synonyms[i]`: extra text prompts for class i; their detections count as class i.
        `tiles`: also search 4 zoomed-in tiles (small objects).
        `embeddings`: ready prompt embeddings, one per class (visual examples, YOLOE only).
        `background`: add BACKGROUND_NAMES as hidden prompts (see there; text prompts only).
        `conf` / `max_det` default to the app's values; the evaluation uses a
        lower floor (0.001), as is standard for computing mAP."""
        if not class_names:
            raise ValueError("No labels to search for.")
        prompts, owner = [], []  # prompt text -> index of the class it belongs to
        for i, name in enumerate(class_names):
            for text in [name, *(synonyms[i] if synonyms else [])]:
                if text not in prompts:
                    prompts.append(text)
                    owner.append(i)
        if background and embeddings is None:
            for text in background_names(prompts):
                prompts.append(text)
                owner.append(-1)  # hidden: suppresses look-alikes, never returned
        self._wait_ready()
        img = load_bgr(path)
        with self._lock:
            if embeddings is not None:
                encode_ms = self._set_embeddings(class_names, embeddings)
                owner = list(range(len(class_names)))
            else:
                encode_ms = self._set_classes(tuple(prompts))
            t0 = time.perf_counter()
            # Hidden names take part of the per-image budget; leave room for the real labels.
            budget = max_det * 3 if -1 in owner else max_det
            raw = self._predict_tiled(img, conf, budget) if tiles else self._predict(img, conf, budget)
            inference_ms = (time.perf_counter() - t0) * 1000

        h, w = img.shape[:2]
        out: list[Detection] = []
        for x1, y1, x2, y2, sc, c, poly in raw:
            if not 0 <= c < len(owner):  # defensive: never map to a label we didn't ask for
                continue
            x1, x2 = float(np.clip(x1, 0, w)), float(np.clip(x2, 0, w))
            y1, y2 = float(np.clip(y1, 0, h)), float(np.clip(y2, 0, h))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            out.append(Detection(owner[c], sc, (round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)),
                                 _simplify(poly) if poly is not None else None))
        out = drop_group_boxes(suppress_background(merge_duplicates(out)), w, h)
        out.sort(key=lambda d: -d.score)
        return DetectionRun(out[:max_det], inference_ms, encode_ms)

    # ---------- visual examples ("find more like this", YOLOE only) ----------

    def _set_embeddings(self, names: list[str], embeddings) -> float:
        t0 = time.perf_counter()
        self._model.set_classes(list(names), embeddings)
        self._classes = None  # text prompts must be re-encoded next time
        return (time.perf_counter() - t0) * 1000

    def example_embeddings(self, class_names: list[str], examples: dict[int, list[tuple[Path, list[float]]]]):
        """Prompt embeddings built from the user's own boxes.

        `examples[i]` = (image path, [x1, y1, x2, y2]) boxes of class i in OTHER
        images (every class needs at least one). Each reference image gives one
        visual embedding per class it contains (YOLOE's visual prompt encoder);
        a class's embeddings are averaged over its reference images. Returns a
        (1, n_classes, dim) tensor. No text encoder is involved."""
        import torch
        import torch.nn.functional as F
        from ultralytics.models.yolo.yoloe import YOLOEVPDetectPredictor

        if not self.is_yoloe:
            raise DetectorNotReady("'Find more like this' needs a YOLOE model (EXAMPLES_MODEL).")
        self._wait_ready()
        by_image: dict[Path, list[tuple[int, list[float]]]] = {}
        for c, items in examples.items():
            for ref, box in items:
                by_image.setdefault(ref, []).append((c, box))
        if sorted(examples) != list(range(len(class_names))):
            raise ValueError("Every class needs at least one example box.")
        with self._lock:
            sums: list = [None] * len(class_names)
            counts = [0] * len(class_names)
            pred = YOLOEVPDetectPredictor(overrides={"task": "detect", "mode": "predict", "save": False, "batch": 1,
                                                     "imgsz": self.imgsz, "verbose": False, "device": self.device})
            for ref, items in by_image.items():
                present = sorted({c for c, _ in items})
                local = {c: k for k, c in enumerate(present)}
                pred.set_prompts({"bboxes": np.array([b for _, b in items], dtype=np.float32),
                                  "cls": np.array([local[c] for c, _ in items])})
                pred.setup_model(model=self._model.model, verbose=False)
                vpe = pred.get_vpe(load_bgr(ref))  # (1, len(present), d)
                for c, k in local.items():
                    v = F.normalize(vpe[0, k].float(), dim=-1)
                    sums[c] = v if sums[c] is None else sums[c] + v
                    counts[c] += 1
            emb = torch.stack([F.normalize(sums[c] / counts[c], dim=-1) for c in range(len(class_names))])
            self._classes = None
        return emb[None]


# ---------- post-processing (pure, unit-tested) ----------

def _iou(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def merge_duplicates(dets: list[Detection], iou: float = MERGE_IOU) -> list[Detection]:
    """Per-class NMS: the same object found by a label name AND a synonym (or by
    the full image AND a tile) is kept once, with the higher score."""
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda d: -d.score):
        if not any(k.class_index == d.class_index and _iou(k.box, d.box) > iou for k in kept):
            kept.append(d)
    return kept


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in text.lower().replace("-", " ").split()}


def background_names(prompts: list[str]) -> list[str]:
    """BACKGROUND_NAMES minus any that share a word with a project prompt
    (label "plastic bottle" removes "bottle"; "cars" removes "car")."""
    taken = set().union(*(_words(p) for p in prompts)) if prompts else set()
    return [n for n in BACKGROUND_NAMES if not _words(n) & taken]


def everyday_labels(names: list[str]) -> bool:
    """Default for the hidden names: on when at least half of the labels ARE
    everyday object names (as in BACKGROUND_NAMES). Off for unusual vocabularies
    (game glitches, litter types), where the evaluation found they suppress
    real objects (eval/results/background_names.csv)."""
    common = {frozenset(_words(n)) for n in BACKGROUND_NAMES}
    return bool(names) and 2 * sum(frozenset(_words(n)) in common for n in names) >= len(names)


def suppress_background(dets: list[Detection], iou: float = BACKGROUND_IOU) -> list[Detection]:
    """Drop label detections that a hidden background name explains better
    (overlapping box with a higher score), then drop all background detections."""
    bg = [d for d in dets if d.class_index < 0]
    return [d for d in dets if d.class_index >= 0
            and not any(b.score > d.score and _iou(b.box, d.box) >= iou for b in bg)]


def drop_group_boxes(dets: list[Detection], w: int, h: int) -> list[Detection]:
    """Remove "group boxes": one big box around several objects of its own class
    (a known open-vocabulary detector failure, e.g. one box around a whole crowd).
    A box covering >= GROUP_AREA of the image that contains the centres of >= 2
    smaller boxes of the same class is dropped; a big box alone is kept (a
    close-up photo of one object is legitimate)."""
    out = []
    for d in dets:
        x, y, bw, bh = d.box
        if bw * bh >= GROUP_AREA * w * h:
            inside = sum(
                1 for o in dets
                if o is not d and o.class_index == d.class_index and o.box[2] * o.box[3] < bw * bh
                and x <= o.box[0] + o.box[2] / 2 <= x + bw and y <= o.box[1] + o.box[3] / 2 <= y + bh
            )
            if inside >= 2:
                continue
        out.append(d)
    return out


_service: DetectorService | None = None


_examples_service: DetectorService | None = None
_examples_lock = threading.Lock()


def get_examples_service() -> DetectorService:
    """YOLOE for "find more like this", loaded on first use (FastAPI dependency)."""
    global _examples_service
    with _examples_lock:
        if _examples_service is None:
            s = get_settings()
            _examples_service = DetectorService(s.examples_model, s.detector_imgsz, text=False)
            _examples_service.load()
    return _examples_service


def get_detector_service() -> DetectorService:
    """The process-wide detector service (FastAPI dependency; tests override it)."""
    global _service
    if _service is None:
        s = get_settings()
        _service = DetectorService(s.detector_model, s.detector_imgsz)
    return _service
