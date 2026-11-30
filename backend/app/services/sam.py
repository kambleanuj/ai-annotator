"""Click-to-segment with a SAM-family model (via Ultralytics).

How it stays fast (see docs/DECISIONS.md, "SAM embedding cache"):
SAM = a heavy *image encoder* (runs once per image, ~0.7 s on CPU) + a light
*prompt decoder* (runs per click, ~50 ms). We run the encoder once per image,
keep the resulting embedding in an in-memory LRU cache, and every click only
runs the decoder.

The Ultralytics predictor keeps one "current image" (its source + `features`).
To switch images without re-encoding we give it the image again with
`setup_source` (cheap) and put the cached `features` back; this mirrors what
`Predictor.set_image` does, minus the encoder. Covered by tests.

Thread safety: the predictor is not thread-safe, so a lock serialises model
use. API endpoints are plain `def` functions (FastAPI runs them in a thread
pool), so other requests (saving annotations etc.) are never blocked.
"""

import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from app.config import get_settings
from app.services.ai_runtime import configure_runtime, pick_device, resolve_weights
from app.services.mask_utils import MaskShape, mask_to_shape
from app.services.sam_refine import (
    COLLAPSE_IOU, MAX_FEEDBACK_POINTS, clean_mask, low_res_iou, pick_mask, violations,
)

logger = logging.getLogger(__name__)

MAX_POINTS = 50
LOGITS_CACHE = 256  # previous low-res masks kept for mask feedback (~256 KB each)


class SamNotReady(RuntimeError):
    """Model still loading or failed to load (message is shown to the user)."""


class PromptError(ValueError):
    """Invalid prompt (message is shown to the user)."""


@dataclass
class SamPrediction:
    shape: MaskShape | None  # None => the model found nothing for these prompts
    score: float
    inference_ms: float
    embed_ms: float | None  # set if the image had to be encoded for this request
    mask: np.ndarray | None = None  # raw boolean mask (used by the evaluation, not sent to the browser)


def load_bgr(path: Path) -> np.ndarray:
    """Working image as the 3-channel BGR uint8 array Ultralytics expects."""
    with PILImage.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])


class SamService:
    def __init__(self, model_name: str, cache_size: int, refine: bool = True) -> None:
        self.model_name = model_name
        self.cache_size = cache_size
        # Stable multi-click refinement (sam_refine.py). False = the plain
        # Phase 5 behaviour, kept so the evaluation can compare both.
        self.refine = refine
        # Low-res logits of earlier predictions, keyed by image + the exact
        # prompts that produced them. The next click looks up "same prompts
        # minus my click" and feeds those logits back (undo just works).
        self._logits: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
        self.device = "?"
        self.status = "not_loaded"  # not_loaded | loading | ready | error
        self.error: str | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._predictor = None
        self._cache: "OrderedDict[tuple[int, str], object]" = OrderedDict()
        self._active: tuple[int, str] | None = None

    # ---------- loading ----------

    def load(self) -> None:
        """Load the model (blocking). Safe to call from a background thread."""
        self.status = "loading"
        try:
            configure_runtime()
            from ultralytics.models.sam import Predictor, SAM2Predictor

            weights = resolve_weights(self.model_name)
            self.device = pick_device()
            cls = SAM2Predictor if self.model_name.startswith("sam2") else Predictor
            t0 = time.perf_counter()
            pred = cls(overrides={
                "model": str(weights), "task": "segment", "mode": "predict", "imgsz": 1024,
                "save": False, "verbose": False, "device": self.device,
            })
            pred.setup_model(model=None)
            self._predictor = pred
            self.status = "ready"
            logger.info("SAM %s ready on %s in %.1fs", self.model_name, self.device, time.perf_counter() - t0)
        except Exception as e:  # report, don't crash the API
            logger.exception("Loading SAM failed")
            self.status, self.error = "error", f"{type(e).__name__}: {e}"
        finally:
            self._ready.set()

    def _wait_ready(self, timeout: float = 120) -> None:
        if self.status == "not_loaded":
            raise SamNotReady("Click-to-segment model is not loaded.")
        if not self._ready.wait(timeout):
            raise SamNotReady("Click-to-segment model is still loading, try again shortly.")
        if self.status != "ready":
            raise SamNotReady(f"Click-to-segment model failed to load: {self.error}")

    # ---------- embedding cache ----------

    def _activate(self, key: tuple[int, str], path: Path) -> float | None:
        """Make `key` the predictor's current image. Returns encoder time (ms) if it ran."""
        if self._active == key:
            return None
        pred = self._predictor
        img = load_bgr(path)
        features = self._cache.get(key)
        if features is not None:
            pred.setup_source(img)
            pred.features = features
            self._cache.move_to_end(key)
            self._active = key
            return None
        t0 = time.perf_counter()
        pred.set_image(img)  # runs the image encoder
        embed_ms = (time.perf_counter() - t0) * 1000
        self._cache[key] = pred.features
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)  # evict least recently used
        self._active = key
        return embed_ms

    def is_cached(self, key: tuple[int, str]) -> bool:
        return key in self._cache

    def prepare(self, key: tuple[int, str], path: Path) -> tuple[bool, float | None]:
        """Compute (or reuse) the embedding for an image. Returns (was_cached, embed_ms)."""
        self._wait_ready()
        with self._lock:
            was_cached = key in self._cache
            return was_cached, self._activate(key, path)

    # ---------- prediction ----------

    def predict(
        self,
        key: tuple[int, str],
        path: Path,
        img_w: int,
        img_h: int,
        points: list[list[float]],
        labels: list[int],
        box: list[float] | None,
    ) -> SamPrediction:
        """Segment one object from clicks (label 1 = object, 0 = background) and/or a box (x1, y1, x2, y2).

        All coordinates are working-image pixels."""
        if len(points) != len(labels):
            raise PromptError("Each point needs a label.")
        if len(points) > MAX_POINTS:
            raise PromptError(f"At most {MAX_POINTS} points.")
        if any(lab not in (0, 1) for lab in labels):
            raise PromptError("Point labels must be 1 (object) or 0 (background).")
        if box is None and 1 not in labels:
            raise PromptError("Give at least one positive click or a box.")
        # Clamp prompts into the image (a click exactly on the border is fine).
        pts = [[min(max(x, 0.0), img_w - 1e-3), min(max(y, 0.0), img_h - 1e-3)] for x, y in points]
        if box is not None:
            x1, y1, x2, y2 = box
            x1, x2 = sorted((min(max(x1, 0.0), img_w), min(max(x2, 0.0), img_w)))
            y1, y2 = sorted((min(max(y1, 0.0), img_h), min(max(y2, 0.0), img_h)))
            if x2 - x1 < 1 or y2 - y1 < 1:
                raise PromptError("The box is too small.")
            box = [x1, y1, x2, y2]

        self._wait_ready()
        with self._lock:
            embed_ms = self._activate(key, path)
            t0 = time.perf_counter()
            if self.refine:
                logits, score = self._refined(key, img_h, img_w, pts, labels, box)
            else:
                logits, score = self._plain(img_h, img_w, pts, labels, box)
            mask = self._full_mask(logits, img_h, img_w)
            inference_ms = (time.perf_counter() - t0) * 1000

        if self.refine and mask.any():
            mask = clean_mask(mask, pts, labels)
        if not mask.any():
            return SamPrediction(None, 0.0, inference_ms, embed_ms, mask)
        return SamPrediction(mask_to_shape(mask), score, inference_ms, embed_ms, mask)

    # ---------- decoding ----------

    def _decode(self, img_h: int, img_w: int, pts, labels, box, mask_input, multimask: bool):
        """Run SAM's prompt encoder + mask decoder on the cached image features.

        Calls the decoder directly (not predictor(...)) because Ultralytics'
        `masks=` path letterboxes the mask like an image, while SAM expects its
        own 256x256 low-res logits back. Returns (logits [C,256,256], scores [C])."""
        import torch

        pred = self._predictor
        dst = (1024, 1024)  # SAM input size (imgsz)
        with torch.inference_mode():
            prepared = pred._prepare_prompts(dst, (img_h, img_w), [box] if box else None,
                                             [pts] if pts else None, [labels] if pts else None, None)
            m = torch.as_tensor(mask_input, dtype=torch.float32)[None, None] if mask_input is not None else None
            if self.model_name.startswith("sam2"):
                points, lab, _ = prepared
                masks, scores = pred._inference_features(pred.features, points, lab, m, multimask)
            else:
                bboxes, points, lab, _ = prepared
                masks, scores = pred._inference_features(pred.features, bboxes, points, lab, m, multimask)
        return masks.float().cpu().numpy(), scores.float().cpu().numpy()

    @staticmethod
    def _full_mask(logits: np.ndarray, img_h: int, img_w: int) -> np.ndarray:
        """256x256 logits (of the 1024 letterboxed input) -> boolean mask at image size."""
        import cv2

        gain = 1024 / max(img_h, img_w)
        ch, cw = max(1, round(img_h * gain / 4)), max(1, round(img_w * gain / 4))  # valid (non-padding) part
        crop = np.ascontiguousarray(logits[:ch, :cw])
        return cv2.resize(crop, (img_w, img_h), interpolation=cv2.INTER_LINEAR) > 0

    def _plain(self, img_h, img_w, pts, labels, box):
        """Phase 5 behaviour: all prompts, no memory; 3 candidates for a lone click."""
        multimask = box is None and len(pts) == 1
        masks, scores = self._decode(img_h, img_w, pts, labels, box, None, multimask)
        best = int(np.argmax(scores))
        return masks[best], float(scores[best])

    def _refined(self, key, img_h, img_w, pts, labels, box):
        """Mask feedback + click cap + consistency guard (see sam_refine.py)."""
        bkey = tuple(box) if box else None
        prompts = tuple((round(x, 2), round(y, 2), lab) for (x, y), lab in zip(pts, labels))
        prev = self._logits.get((key, bkey, prompts[:-1])) if prompts else None

        if prev is None:
            multimask = box is None and len(pts) == 1
            masks, scores = self._decode(img_h, img_w, pts, labels, box, None, multimask)
            areas = (masks > 0).sum(axis=(1, 2))
            best = pick_mask(scores, areas) if multimask else int(np.argmax(scores))
            logits, score = masks[best], float(scores[best])
        else:
            n = MAX_FEEDBACK_POINTS
            masks, scores = self._decode(img_h, img_w, pts[-n:], labels[-n:], box, prev, False)
            logits, score = masks[0], float(scores[0])
            # Guard: the result must respect ALL clicks and not collapse after one correction.
            bad = violations(self._full_mask(logits, img_h, img_w), pts, labels)
            if bad or low_res_iou(logits, prev) < COLLAPSE_IOU:
                alt, alt_scores = self._decode(img_h, img_w, pts, labels, box, None, False)
                alt_bad = violations(self._full_mask(alt[0], img_h, img_w), pts, labels)
                if alt_bad < bad:
                    logits, score = alt[0], float(alt_scores[0])

        self._logits[(key, bkey, prompts)] = logits
        self._logits.move_to_end((key, bkey, prompts))
        while len(self._logits) > LOGITS_CACHE:
            self._logits.popitem(last=False)
        return logits, score


_service: SamService | None = None


def get_sam_service() -> SamService:
    """The process-wide SAM service (FastAPI dependency; tests override it)."""
    global _service
    if _service is None:
        s = get_settings()
        _service = SamService(s.sam_model, s.sam_cache_size)
    return _service
