"""Copy-paste augmentation for the project model: does it help with few images?

Copy-paste (Ghiasi et al., "Simple Copy-Paste is a Strong Data Augmentation Method
for Instance Segmentation", CVPR 2021, arXiv:2012.07177) cuts objects out along
their outline during training and pastes them elsewhere, so a small dataset shows
each object in more places and on more backgrounds. Ultralytics' implementation
(`copy_paste`, mode "flip": mirrored copies of the image's own objects) is used.

Protocol: identical to detector_eval's ":project" (every second image is the test
set, YOLO11n trained on the other half, same seed and epochs). Variants:
  none         no copy-paste (the project model so far)
  outlines     copy-paste with the true outlines (a user who draws polygons / SAM masks)
  rectangles   copy-paste with the boxes as rectangles (a user who draws only boxes)
Datasets without outlines (game) only get "none" and "rectangles".
Writes eval/results/copypaste_summary.csv.

    docker compose run --rm backend python -m eval.copypaste_eval
"""

from __future__ import annotations

import argparse
import csv
import time

from eval.common import RESULTS, available_datasets, load_dataset, log, setup_logging
from eval.detector_eval import EVAL_FLOOR, coco_eval, outline, split_ids, train_project_model

P = 0.5  # fraction of objects pasted (the app's project_model.COPY_PASTE candidate)
FIELDS = ["dataset", "variant", "copy_paste", "images_train", "map50", "map50_95", "train_min"]


def save(rows: list[dict]) -> None:
    path = RESULTS / "copypaste_summary.csv"
    done = {r["dataset"] for r in rows}
    old = []
    if path.exists():
        with open(path, newline="") as f:
            old = [r for r in csv.DictReader(f) if r["dataset"] not in done]
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(old + rows)
    log.info("Wrote %s", path)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--variants", default="none,outlines,rectangles")
    args = ap.parse_args(argv)
    from ultralytics import YOLO

    rows = []
    for name in available_datasets(args.datasets.split(",") if args.datasets else None):
        ds = load_dataset(name)
        test, ref = split_ids(ds, {"project"}, None)
        cats = sorted(ds.coco.dataset["categories"], key=lambda c: c["id"])
        has_outlines = any(outline(a) for a in ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=ref, iscrowd=False)))
        for variant in args.variants.split(","):
            if variant == "outlines" and not has_outlines:
                log.info("  %s: no outlines, skipping 'outlines'", name)
                continue
            cp = 0.0 if variant == "none" else P
            t0 = time.perf_counter()
            model = YOLO(train_project_model(ds, ref, cats, copy_paste=cp, outlines=variant == "outlines"))
            minutes = (time.perf_counter() - t0) / 60
            results = []
            for iid in test:
                r = model.predict(str(ds.image_path(iid)), imgsz=640, conf=EVAL_FLOOR, max_det=100, device="cpu",
                                  verbose=False)[0]
                for (x1, y1, x2, y2), sc, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    results.append({"image_id": iid, "category_id": cats[int(c)]["id"],
                                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(sc)})
            ev = coco_eval(ds, results, test)
            rows.append({"dataset": name, "variant": variant, "copy_paste": cp, "images_train": len(ref),
                         "map50": round(float(ev.stats[1]), 4) if ev else 0.0,
                         "map50_95": round(float(ev.stats[0]), 4) if ev else 0.0, "train_min": round(minutes, 1)})
            log.info("  %s %-10s mAP@0.5 %.3f", name, variant, rows[-1]["map50"])
        save(rows)  # after every dataset


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    log.info("Done in %.1f min", (time.perf_counter() - t0) / 60)
