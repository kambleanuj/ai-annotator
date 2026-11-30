"""Combined auto-label: project model for well-trained classes, label names for the rest.

Question: the project model (YOLO11n trained on the user's finished images) is
excellent for classes with many examples and useless for classes with few
(TACO: 0.02 mAP), while the open-vocabulary detector (label names) is the
opposite. Which rule combines them best?

Protocol (same split as detector_eval's ":half" / ":project"): every second
image is the test set; the project model is trained only on the other half.
Both detectors run once on the test half, then every rule is scored on the
same predictions:
  text              label names only (YOLO-World v2-s), the app's default
  project           project model only
  switch>=N         class uses the project model if it had >= N training boxes, else label names
  union>=N          like switch, but classes below N get BOTH detectors' boxes
N = 1, 3, 5, 10, 20, 50. The app's rule is project_model.CLASS_MIN_BOXES.
Writes eval/results/combined_summary.csv.

    docker compose run --rm backend python -m eval.combined_eval
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter

from eval.common import RESULTS, available_datasets, load_dataset, load_detector, log, setup_logging
from eval.detector_eval import EVAL_FLOOR, coco_eval, split_ids, train_project_model

TEXT_MODEL = "yolov8s-worldv2.pt"
THRESHOLDS = [1, 3, 5, 10, 20, 50]


def combine(text: list[dict], project: list[dict], use_project: set[int], union: bool) -> list[dict]:
    """Detections (COCO result dicts) of the combined rule. `use_project` = category ids
    handled by the project model; others come from the text detector (and, with
    `union`, from both)."""
    out = [r for r in project if r["category_id"] in use_project or union]
    return out + [r for r in text if r["category_id"] not in use_project]


def save(rows: list[dict]) -> None:
    """Write the rows, keeping other datasets' rows from an earlier (partial) run."""
    path = RESULTS / "combined_summary.csv"
    done = {r["dataset"] for r in rows}
    old = []
    if path.exists():
        with open(path, newline="") as f:
            old = [{k: r.get(k) for k in rows[0]} for r in csv.DictReader(f) if r["dataset"] not in done]
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(old + rows)
    log.info("Wrote %s", path)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=None)
    args = ap.parse_args(argv)
    from ultralytics import YOLO

    svc = load_detector(TEXT_MODEL)
    rows = []
    for name in available_datasets(args.datasets.split(",") if args.datasets else None):
        ds = load_dataset(name)
        test, ref = split_ids(ds, {"project"}, None)  # identical split to detector_eval
        cats = sorted(ds.coco.dataset["categories"], key=lambda c: c["id"])
        names = [c["name"] for c in cats]
        counts = Counter(a["category_id"] for a in ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=ref, iscrowd=False)))

        text, t_ms = [], []
        for iid in test:
            run = svc.detect(ds.image_path(iid), names, conf=EVAL_FLOOR, max_det=100)
            t_ms.append(run.inference_ms)
            text += [{"image_id": iid, "category_id": cats[d.class_index]["id"],
                      "bbox": [float(v) for v in d.box], "score": float(d.score)} for d in run.detections]

        model = YOLO(train_project_model(ds, ref, cats))
        project = []
        for iid in test:
            r = model.predict(str(ds.image_path(iid)), imgsz=640, conf=EVAL_FLOOR, max_det=100, device="cpu",
                              verbose=False)[0]
            for (x1, y1, x2, y2), sc, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                project.append({"image_id": iid, "category_id": cats[int(c)]["id"],
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(sc)})

        def score(rule: str, results: list[dict], n_project: int) -> None:
            ev = coco_eval(ds, results, test)
            rows.append({"dataset": name, "rule": rule, "classes_project": n_project, "classes": len(cats),
                         "map50": round(float(ev.stats[1]), 4) if ev else 0.0,
                         "map50_95": round(float(ev.stats[0]), 4) if ev else 0.0})
            log.info("  %s %-12s project classes %3d  mAP@0.5 %.3f", name, rule, n_project, rows[-1]["map50"])

        score("text", text, 0)
        score("project", project, len(cats))
        for n in THRESHOLDS:
            use = {c["id"] for c in cats if counts[c["id"]] >= n}
            score(f"switch>={n}", combine(text, project, use, union=False), len(use))
            score(f"union>={n}", combine(text, project, use, union=True), len(use))
        save(rows)  # after every dataset: an interrupted run keeps what it finished



if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    log.info("Done in %.1f min", (time.perf_counter() - t0) / 60)
