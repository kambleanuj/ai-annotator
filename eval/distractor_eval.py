"""Hidden "background names" for auto-label: do they help when the project lacks a label?

An open-vocabulary detector has to choose among the names it is given. With only
"person, bus" a car becomes a "bus". The app can add common object names as
hidden extra prompts (app/services/detector.py, BACKGROUND_NAMES): a box that a
hidden name explains better is dropped, the hidden boxes are never shown.

Two settings, each with and without the hidden names:
* COCO, "few labels": groups of 4 COCO classes are the project's labels (as a
  user who defined only some classes); scored on ALL images, mAP@0.5 over those
  4 classes, so look-alike false positives count. Mean over GROUPS groups.
  NOTE: the hidden list shares many words with COCO's classes, so this is the
  favourable case.
* TACO and game: all classes as labels (unusual domains). Checks the hidden names
  do not suppress real objects there.
Also precision / recall at the app's 0.30 slider and median inference time.

    docker compose run --rm backend python -m eval.distractor_eval
"""

from __future__ import annotations

import argparse
import random
import time

import numpy as np

from eval.common import RESULTS, available_datasets, load_dataset, load_detector, log, merge_rows, setup_logging
from eval.detector_eval import APP_THRESHOLD, EVAL_FLOOR, coco_eval, match_at, write_csv

GROUPS = 6
GROUP_SIZE = 4


def run(svc, ds, ids, cats, background: bool):
    names = [c["name"] for c in cats]
    results, times = [], []
    for iid in ids:
        r = svc.detect(ds.image_path(iid), names, conf=EVAL_FLOOR, max_det=100, background=background)
        times.append(r.inference_ms)
        results += [{"image_id": iid, "category_id": cats[d.class_index]["id"],
                     "bbox": [float(v) for v in d.box], "score": float(d.score)} for d in r.detections]
    return results, times


def score(ds, ids, cats, results):
    ev = coco_eval(ds, results, ids) if results else None
    cat_ids = {c["id"] for c in cats}
    if ev:  # mAP over the searched classes only
        from contextlib import redirect_stdout
        from io import StringIO

        with redirect_stdout(StringIO()):
            ev.params.catIds = sorted(cat_ids)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
    tp = n_det = n_gt = 0
    for iid in ids:
        gts = [a for a in ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=[iid], iscrowd=False)) if a["category_id"] in cat_ids]
        dets = [r for r in results if r["image_id"] == iid and r["score"] >= APP_THRESHOLD]
        t, d, _ = match_at(gts, dets)
        tp, n_det, n_gt = tp + t, n_det + d, n_gt + len(gts)
    return (float(ev.stats[1]) if ev else 0.0, tp / n_det if n_det else 0.0, tp / n_gt if n_gt else 0.0)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolov8s-worldv2.pt")
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--max-images", type=int, default=100)
    args = ap.parse_args(argv)
    svc = load_detector(args.model)
    rows = []
    for name in available_datasets(args.datasets.split(",") if args.datasets else None):
        ds = load_dataset(name)
        ids = ds.image_ids[: args.max_images]
        if name == "coco":
            present = sorted({a["category_id"] for a in ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=ids))})
            by_id = {c["id"]: c for c in ds.coco.dataset["categories"]}
            rng = random.Random(0)
            groups = [[by_id[i] for i in rng.sample(present, GROUP_SIZE)] for _ in range(GROUPS)]
            setting = f"{GROUP_SIZE} of 80 classes as labels, {GROUPS} groups"
        else:
            groups = [sorted(ds.coco.dataset["categories"], key=lambda c: c["id"])]
            setting = "all classes as labels"
        for bg in (False, True):
            t0 = time.perf_counter()
            scores, times = [], []
            for cats in groups:
                res, t = run(svc, ds, ids, cats, bg)
                scores.append(score(ds, ids, cats, res))
                times += t
            m = np.mean(scores, axis=0)
            rows.append({"model": args.model, "dataset": name, "hidden_names": "yes" if bg else "no", "setting": setting,
                         "images": len(ids), "map50": round(float(m[0]), 4), "precision_at_0.30": round(float(m[1]), 3),
                         "recall_at_0.30": round(float(m[2]), 3), "infer_ms_median": round(float(np.median(times)), 1),
                         "groups": "; ".join(",".join(c["name"] for c in g) for g in groups) if name == "coco" else ""})
            log.info("%s (%.0fs)", rows[-1], time.perf_counter() - t0)
    path = RESULTS / "background_names.csv"
    write_csv(path, merge_rows(path, rows, keys=("model", "dataset", "hidden_names")))


if __name__ == "__main__":
    main()
