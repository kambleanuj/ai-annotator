"""Shared helpers for the evaluation scripts (run inside the backend container).

Every prepared dataset lives in eval/data/<name>/ as
    images/<file>            the images (EXIF already applied, 8-bit RGB JPEG/PNG)
    annotations.json         COCO format: boxes + segmentation polygons, categories
    sources.csv              where every image comes from, its author and license
so all scripts read the three domains the same way (pycocotools).
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
DATA = EVAL_DIR / "data"
RESULTS = EVAL_DIR / "results"
FAILURES = RESULTS / "failures"
DATASETS = ("coco", "taco", "game")
DOMAIN = {"coco": "Everyday photos (COCO)", "taco": "Litter in the wild (TACO)", "game": "Game screenshots + glitches"}

log = logging.getLogger("eval")


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("ultralytics", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@dataclass
class Dataset:
    name: str
    root: Path
    coco: "object"  # pycocotools.coco.COCO

    @property
    def image_ids(self) -> list[int]:
        return sorted(self.coco.getImgIds())

    def image_path(self, image_id: int) -> Path:
        return self.root / "images" / self.coco.imgs[image_id]["file_name"]

    def categories(self) -> list[dict]:
        """Categories that actually occur in this dataset, by id."""
        used = {a["category_id"] for a in self.coco.dataset["annotations"]}
        return [c for c in sorted(self.coco.dataset["categories"], key=lambda c: c["id"]) if c["id"] in used]

    def mask(self, ann: dict) -> np.ndarray:
        return self.coco.annToMask(ann).astype(bool)


def load_dataset(name: str) -> Dataset:
    from pycocotools.coco import COCO

    root = DATA / name
    path = root / "annotations.json"
    if not path.exists():
        raise SystemExit(f"Dataset '{name}' not prepared: run  python -m eval.download_data --only {name}")
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints progress
        coco = COCO(str(path))
    return Dataset(name, root, coco)


def available_datasets(names: list[str] | None = None) -> list[str]:
    names = names or list(DATASETS)
    return [n for n in names if (DATA / n / "annotations.json").exists()]


# ---------- masks ----------

def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def polygon_to_mask(points, h: int, w: int) -> np.ndarray:
    """Rasterise a polygon given in continuous image coordinates (pixel (c, r)
    covers [c, c+1) x [r, r+1)). A pixel is inside if its centre is: shift by
    -0.5 so that cv2's integer-grid fill matches that convention."""
    m = np.zeros((h, w), np.uint8)
    if points is None or len(points) < 3:
        return m.astype(bool)
    pts = np.round((np.asarray(points, np.float64) - 0.5) * 16).astype(np.int32)  # 4 fractional bits
    cv2.fillPoly(m, [pts], 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def box_to_mask(x: float, y: float, w: float, h: float, img_h: int, img_w: int) -> np.ndarray:
    """Pixels whose centre lies inside the box [x, x+w) x [y, y+h) (exact, no fill-boundary bias)."""
    m = np.zeros((img_h, img_w), bool)
    c1, c2 = max(0, int(np.ceil(x - 0.5))), min(img_w, int(np.ceil(x + w - 0.5)))
    r1, r2 = max(0, int(np.ceil(y - 0.5))), min(img_h, int(np.ceil(y + h - 0.5)))
    m[r1:r2, c1:c2] = True
    return m


def mask_bbox(m: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(m)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1 - xs.min()), float(ys.max() + 1 - ys.min())


# ---------- models (the app's own services, so we measure what users get) ----------

def load_sam(spec: str):
    """`sam2.1_t.pt` = the app's behaviour (stable multi-click refinement);
    `sam2.1_t.pt:plain` = all clicks re-sent, no mask feedback (before Phase 9b)."""
    from app.services.sam import SamService

    model_name, _, variant = spec.partition(":")
    svc = SamService(model_name, cache_size=1, refine=variant != "plain")
    svc.load()
    if svc.status != "ready":
        raise SystemExit(f"SAM model {model_name} failed to load: {svc.error}")
    return svc


def parse_spec(spec: str) -> tuple[str, set[str]]:
    """"yolov8s-worldv2.pt:syn+tiles" -> ("yolov8s-worldv2.pt", {"syn", "tiles"})."""
    model, _, opts = spec.partition(":")
    return model, set(filter(None, opts.split("+")))


def load_detector(spec: str, imgsz: int = 640):
    from app.services.detector import DetectorService

    model_name, opts = parse_spec(spec)
    svc = DetectorService(model_name, imgsz=imgsz, text="examples" not in opts)
    svc.load()
    if svc.status != "ready":
        raise SystemExit(f"Detector {model_name} failed to load: {svc.error}")
    return svc


# ---------- output ----------

def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def read_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def outline(img: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], thickness: int = 2) -> None:
    """Draw a mask's outline onto an RGB image (in place)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, thickness)


def crop_around(img: np.ndarray, box: tuple[float, float, float, float], margin: float = 0.5, min_size: int = 256):
    """Crop of the image around a box (with margin), and the crop's offset."""
    h, w = img.shape[:2]
    x, y, bw, bh = box
    cx, cy = x + bw / 2, y + bh / 2
    half = max(bw, bh) * (1 + margin) / 2
    half = max(half, min_size / 2)
    x1, y1 = int(max(0, cx - half)), int(max(0, cy - half))
    x2, y2 = int(min(w, cx + half)), int(min(h, cy + half))
    return img[y1:y2, x1:x2], (x1, y1)


def fmt(v, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:.{digits}f}" if isinstance(v, float) else str(v)


def merge_rows(path: Path, new: list[dict], keys: tuple[str, ...] = ("model", "dataset")) -> list[dict]:
    """Rows of the CSV at `path` whose (model, dataset) was NOT re-run, plus the new rows.

    Lets the scripts be run per dataset or per model without losing earlier results."""
    import csv

    done = {tuple(str(r[k]) for k in keys) for r in new}
    old = []
    if path.exists():
        with open(path, newline="") as f:
            old = [r for r in csv.DictReader(f) if tuple(r[k] for k in keys) not in done]
    return old + new
