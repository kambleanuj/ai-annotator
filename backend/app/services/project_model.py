"""Per-project detector: fine-tune a small YOLO on the project's own finished images.

Why: open-vocabulary detectors fail on unfamiliar domains (our evaluation:
mAP@0.5 0.05 on litter with label names), while a detector trained on even a few
dozen of the user's own annotations learns exactly their classes and image
style. This keeps the tool general-purpose: nothing is trained in advance; each
project can teach its own model from its own data.

Model: YOLO11n (Ultralytics, 2.6 M parameters, COCO-pretrained weights as the
starting point), closed-set with the project's label names. Small enough to
train on a CPU in minutes.

Flow:
  1. `prepare_dataset` (in the API request): writes the "done" images and their
     boxes as a YOLO dataset under /data/models/projects/<id>/dataset.
  2. `start` launches `python -m app.services.project_model <id>` as a separate
     PROCESS, so training never blocks the API and a crash can't take it down.
  3. The child trains and writes progress to status.json; the API reads it.
  4. When done, auto-label can use runs/train/weights/best.pt ("project model").
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from app.config import get_settings

BASE_MODEL = "yolo11n.pt"
MIN_IMAGES = 8  # fewer finished images: not enough to learn anything useful
VAL_FRACTION = 0.2
MAX_EPOCHS, MIN_EPOCHS = 60, 15
TARGET_ITERATIONS = 1500  # images x epochs: enough steps for a few dozen images
# "combined" auto-label: classes with fewer training boxes use the label names instead.
# Chosen with eval/combined_eval.py: 3-10 are within 0.01 mAP of each other on all three
# test domains; 5 is the safer floor (docs/DECISIONS.md, "Phase 9c").
CLASS_MIN_BOXES = 5
RETRAIN_EVERY = 10  # automatic retraining: after this many newly finished images
# Copy-paste augmentation (Ghiasi et al., CVPR 2021): during training, objects are cut
# out and pasted (mirrored) elsewhere in the image, so a few dozen images show each object
# in more places. Fraction of objects pasted; 0 = off. Measured with eval/copypaste_eval.py
# (docs/DECISIONS.md, "Phase 9d"): pasting each object's BOX as a rectangle helped
# (games 0.873 -> 0.915 mAP@0.5) and was never worse than pasting the exact outline, so
# the app pastes rectangles for every annotation, boxes and polygons alike.
COPY_PASTE = 0.5


@dataclass
class Sample:
    image: Path
    width: int
    height: int
    boxes: list[tuple[int, float, float, float, float]]  # class index, x, y, w, h (pixels)
    # Outline of each box's object ([[x, y], ...] in pixels) or None for a plain box.
    outlines: list[list[list[float]] | None] | None = None


def project_root(project_id: int) -> Path:
    return get_settings().models_dir / "projects" / str(project_id)


def status_path(project_id: int) -> Path:
    return project_root(project_id) / "status.json"


def weights_path(project_id: int) -> Path:
    return project_root(project_id) / "runs" / "train" / "weights" / "best.pt"


def read_status(project_id: int) -> dict:
    p = status_path(project_id)
    if not p.exists():
        return {"state": "none"}
    st = json.loads(p.read_text())
    if st.get("state") == "training" and not _alive(st.get("pid")):
        st.update(state="failed", error="Training stopped unexpectedly (server restarted?).")
    return st


def write_status(project_id: int, **fields) -> None:
    p = status_path(project_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    st = json.loads(p.read_text()) if p.exists() else {}
    st.update(fields)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st))
    tmp.replace(p)  # atomic: the API never reads a half-written file


def _alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    # A finished child stays a zombie until reaped; treat that as not alive.
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return True


def delete(project_id: int) -> None:
    """Remove a project's trained model and dataset (when the project is deleted)."""
    _loaded.pop(project_id, None)
    shutil.rmtree(project_root(project_id), ignore_errors=True)


def class_counts(samples: list[Sample], names: list[str]) -> dict[str, int]:
    """Training boxes per class name (stored with the model; decides "combined" mode)."""
    counts = dict.fromkeys(names, 0)
    for s in samples:
        for c, *_ in s.boxes:
            counts[names[c]] += 1
    return counts


def project_classes(status: dict, label_names: list[str], min_boxes: int = CLASS_MIN_BOXES) -> set[str]:
    """Label names the project model should handle in "combined" mode: it was
    trained on them with at least `min_boxes` boxes. Every other label (rare,
    or added after training) is searched by name with the open-vocabulary
    detector. Models trained before counts were stored: all their classes."""
    trained = status.get("names") or []
    counts = status.get("counts")
    return {n for n in label_names if n in trained and (counts is None or counts.get(n, 0) >= min_boxes)}


def epochs_for(n_images: int) -> int:
    return max(MIN_EPOCHS, min(MAX_EPOCHS, math.ceil(TARGET_ITERATIONS / max(1, n_images))))


def label_lines(s: Sample, polygons: bool) -> list[str]:
    """YOLO label lines of one image. With `polygons` every object is written as a
    polygon: its outline, or its box as a rectangle. Copy-paste needs polygons, and
    Ultralytics drops ALL polygons of a dataset that mixes them with plain boxes."""
    from app.services.export_formats import yolo_bbox, yolo_line, yolo_polygon

    outlines = s.outlines or [None] * len(s.boxes)
    lines = []
    for (c, x, y, w, h), pts in zip(s.boxes, outlines):
        if not polygons:
            lines.append(yolo_line(c, yolo_bbox(x, y, w, h, s.width, s.height)))
            continue
        if not pts or len(pts) < 3:
            pts = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        lines.append(yolo_line(c, yolo_polygon(pts, s.width, s.height)))
    return lines


def write_dataset(samples: list[Sample], names: list[str], root: Path, seed: int = 0,
                  polygons: bool = False) -> Path:
    """YOLO dataset (images/{train,val}, labels/{train,val}, data.yaml). Returns data.yaml.
    `polygons`: write outlines (needed for copy-paste); the detector still learns boxes."""
    import yaml

    if root.exists():
        shutil.rmtree(root)
    order = list(range(len(samples)))
    random.Random(seed).shuffle(order)
    n_val = max(1, round(VAL_FRACTION * len(samples)))
    for k, i in enumerate(order):
        s = samples[i]
        split = "val" if k < n_val else "train"
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        stem = f"{k:05d}"
        dst = root / "images" / split / f"{stem}{s.image.suffix.lower()}"
        try:
            os.link(s.image, dst)  # same volume: no copy
        except OSError:
            shutil.copy(s.image, dst)
        lines = label_lines(s, polygons)
        (root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    data = {"path": str(root), "train": "images/train", "val": "images/val", "names": dict(enumerate(names))}
    (root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return root / "data.yaml"


def train(data_yaml: Path, out_dir: Path, epochs: int, on_epoch=None, threads: int | None = None,
          copy_paste: float = 0.0) -> dict:
    """Fine-tune YOLO11n. Returns {"weights", "map50", "map50_95"} (on the val split)."""
    from ultralytics import YOLO

    from app.services.ai_runtime import configure_runtime, resolve_weights

    configure_runtime()
    if threads:
        # Ultralytics resets PyTorch's thread count to its NUM_THREADS when training
        # starts (select_device), so the limit has to be set there.
        from ultralytics.utils import torch_utils

        torch_utils.NUM_THREADS = threads
    model = YOLO(str(resolve_weights(BASE_MODEL)))
    if on_epoch:
        model.add_callback("on_fit_epoch_end", lambda tr: on_epoch(tr.epoch + 1, tr.metrics or {}))
    model.train(
        data=str(data_yaml), epochs=epochs, imgsz=640, batch=8, device="cpu", workers=0,
        project=str(out_dir), name="train", exist_ok=True, patience=max(10, epochs // 3),
        plots=False, verbose=False, seed=0, deterministic=True, amp=False, cache=False,
        copy_paste=copy_paste, copy_paste_mode="flip",
    )
    m = model.trainer.metrics or {}
    return {
        "weights": str(Path(model.trainer.best)),
        "map50": round(float(m.get("metrics/mAP50(B)", 0.0)), 4),
        "map50_95": round(float(m.get("metrics/mAP50-95(B)", 0.0)), 4),
    }


def start(project_id: int, samples: list[Sample], names: list[str], trigger: str = "manual",
          image_ids: list[int] | None = None) -> dict:
    """Prepare the dataset and launch training in a child process. Returns the new status."""
    if read_status(project_id).get("state") == "training":
        raise RuntimeError("A training run is already in progress for this project.")
    if len(samples) < MIN_IMAGES:
        raise ValueError(f"Mark at least {MIN_IMAGES} annotated images as done first (now {len(samples)}).")
    root = project_root(project_id)
    data_yaml = write_dataset(samples, names, root / "dataset", polygons=COPY_PASTE > 0)
    shutil.rmtree(root / "runs", ignore_errors=True)
    epochs = epochs_for(len(samples))
    write_status(project_id, state="training", pid=None, started=time.time(), finished=None, error=None,
                 epoch=0, epochs=epochs, images=len(samples), names=names, counts=class_counts(samples, names),
                 map50=None, map50_95=None, trigger=trigger,
                 image_ids=image_ids or [])  # the mistake finder notes which images the model has seen
    with open(root / "train.log", "w") as log:  # the child keeps its own copy of the handle
        proc = subprocess.Popen(  # noqa: S603 - fixed module, our own arguments
            [sys.executable, "-m", "app.services.project_model", str(project_id), str(data_yaml), str(epochs)],
            stdout=subprocess.DEVNULL, stderr=log, start_new_session=True,
        )
    write_status(project_id, pid=proc.pid)
    return read_status(project_id)


def _child(project_id: int, data_yaml: Path, epochs: int) -> None:
    # Training runs while the user keeps annotating (also when started automatically):
    # lower priority and half the cores, so SAM clicks and auto-label stay responsive.
    os.nice(10)
    def on_epoch(epoch: int, metrics: dict) -> None:
        write_status(project_id, epoch=epoch, map50=round(float(metrics.get("metrics/mAP50(B)", 0.0)), 4))

    try:
        res = train(data_yaml, project_root(project_id) / "runs", epochs, on_epoch,
                    threads=max(1, (os.cpu_count() or 2) // 2), copy_paste=COPY_PASTE)
        write_status(project_id, state="ready", finished=time.time(), map50=res["map50"], map50_95=res["map50_95"])
    except Exception as e:  # noqa: BLE001 - reported to the user through status.json
        write_status(project_id, state="failed", finished=time.time(), error=f"{type(e).__name__}: {e}")
        raise


# ---------- inference ----------

_loaded: dict[int, tuple[float, object]] = {}  # project id -> (weights mtime, YOLO model)


def detect(project_id: int, image_path: Path, conf: float = 0.01, max_det: int = 100):
    """Run the project's model. Returns list of (class index, score, (x, y, w, h))."""
    from ultralytics import YOLO

    w = weights_path(project_id)
    mtime = w.stat().st_mtime
    if project_id not in _loaded or _loaded[project_id][0] != mtime:
        _loaded.clear()  # keep one project model in memory
        _loaded[project_id] = (mtime, YOLO(str(w)))
    model = _loaded[project_id][1]
    r = model.predict(str(image_path), imgsz=640, conf=conf, max_det=max_det, device="cpu", verbose=False)[0]
    out = []
    for (x1, y1, x2, y2), sc, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        out.append((int(c), float(sc), (round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2))))
    return out


if __name__ == "__main__":
    _child(int(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
