"""Auto-label quality: open-vocabulary detection with the dataset's class names as prompts.

Exactly what the app does when the user presses A: the label NAMES are the only
class information the detector gets. Scored with pycocotools:
  mAP@0.5 and mAP@0.5:0.95 (boxes), per dataset and per class;
  precision / recall at the app's default confidence slider (0.30, IoU 0.5),
  which is what a user sees before touching the slider.
Detections use a 0.001 score floor (standard for mAP) and max 100 per image.

Variants: "model:opt+opt" with opt = syn (label synonyms from eval/prompts/<dataset>.json),
tiles (2 x 2 zoomed tiles), examples (YOLOE visual examples, k per class, from the other
half of the images), half (text prompts on the same test half, the fair baseline for examples), project (YOLO11n
fine-tuned on the other half's ground truth, like "Train project model"; spec "yolo11n.pt:project").

Failure examples (images with the most missed objects at 0.30) go to
eval/results/failures/det_<dataset>_<rank>_<model>.png:
green = ground truth, red = detections >= 0.30 (label + score).

    docker compose run --rm backend python -m eval.detector_eval
    docker compose run --rm backend python -m eval.detector_eval --models yolov8s-worldv2.pt --max-images 20
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np

from eval.common import (
    EVAL_DIR, FAILURES, RESULTS, available_datasets, load_dataset, load_detector, log, merge_rows, parse_spec,
    read_rgb, setup_logging,
)

DEFAULT_MODELS = "yolov8s-worldv2.pt,yolov8m-worldv2.pt,yoloe-11s-seg.pt"
APP_THRESHOLD = 0.30
EVAL_FLOOR = 0.001


def box_iou(a, b) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match_at(gts: list[dict], dets: list[dict], thr: float = 0.5) -> tuple[int, int, list[dict]]:
    """Greedy one-to-one matching (highest score first, same class, IoU >= thr).
    Returns (true positives, detections, missed ground-truth objects)."""
    used = set()
    tp = 0
    for d in sorted(dets, key=lambda d: -d["score"]):
        best, best_iou = None, thr
        for j, g in enumerate(gts):
            if j in used or g["category_id"] != d["category_id"]:
                continue
            v = box_iou(d["bbox"], g["bbox"])
            if v >= best_iou:
                best, best_iou = j, v
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(dets), [g for j, g in enumerate(gts) if j not in used]


def split_ids(ds, opts: set[str], max_images: int | None) -> tuple[list[int], list[int]]:
    """(test images, reference images). Variants that compare with visual examples
    ("examples", and "half" = the text baseline on the same images) are scored on
    every second image only; the other half supplies the example boxes, so no
    example ever comes from a test image."""
    ids = ds.image_ids[:max_images] if max_images else ds.image_ids
    return (ids[1::2], ids[0::2]) if opts & {"examples", "half", "project"} else (ids, [])


def pick_examples(ds, ref_ids: list[int], cats: list[dict], k: int) -> dict[int, list[tuple]]:
    """Up to k example boxes per class from the reference images (first come, as a
    user would; boxes >= 16 x 16 px preferred, they make clearer examples)."""
    out = {}
    for ci, c in enumerate(cats):
        anns = ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=ref_ids, catIds=[c["id"]], iscrowd=False))
        anns = sorted(anns, key=lambda a: (a["bbox"][2] < 16 or a["bbox"][3] < 16, a["image_id"], a["id"]))
        anns = [a for a in anns if a["bbox"][2] >= 4 and a["bbox"][3] >= 4][:k]
        if anns:
            out[ci] = [(ds.image_path(a["image_id"]), [a["bbox"][0], a["bbox"][1],
                        a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]) for a in anns]
    return out


def load_synonyms(name: str) -> dict[str, list[str]]:
    p = EVAL_DIR / "prompts" / f"{name}.json"
    return {k: v for k, v in json.loads(p.read_text()).items() if not k.startswith("_")} if p.exists() else {}


def train_project_model(ds, ref_ids: list[int], cats: list[dict], copy_paste: float = 0.0,
                        outlines: bool = True) -> str:
    """Fine-tune YOLO11n on the reference half (ground truth), exactly as the app's
    "Train project model" does with a project's finished images. Returns weights path.
    `copy_paste` > 0: copy-paste augmentation, pasting the true outlines (`outlines`)
    or only the boxes as rectangles (what a user who draws only boxes gets)."""
    import tempfile

    from app.services import project_model

    index = {c["id"]: i for i, c in enumerate(cats)}
    samples = []
    for iid in ref_ids:
        info = ds.coco.imgs[iid]
        anns = ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=[iid], iscrowd=False))
        samples.append(project_model.Sample(ds.image_path(iid), info["width"], info["height"],
                                            [(index[a["category_id"]], *a["bbox"]) for a in anns],
                                            [outline(a) if outlines else None for a in anns]))
    root = Path(tempfile.mkdtemp(prefix=f"project-{ds.name}-"))
    data = project_model.write_dataset(samples, [c["name"] for c in cats], root / "dataset", polygons=copy_paste > 0)
    epochs = project_model.epochs_for(len(samples))
    t0 = time.perf_counter()
    res = project_model.train(data, root / "runs", epochs, copy_paste=copy_paste)
    log.info("  %s: trained YOLO11n on %d images, %d epochs, %.1f min (val mAP@0.5 %.3f)",
             ds.name, len(samples), epochs, (time.perf_counter() - t0) / 60, res["map50"])
    return res["weights"]


def outline(ann: dict) -> list[list[float]] | None:
    """One polygon ([[x, y], ...]) of a COCO annotation, like an outline drawn in the app;
    multi-part objects are joined into one polygon (Ultralytics' COCO converter does the same)."""
    seg = ann.get("segmentation")
    if not isinstance(seg, list) or not seg:
        return None
    if len(seg) > 1:
        import numpy as np
        from ultralytics.data.converter import merge_multi_segment

        pts = np.concatenate(merge_multi_segment(seg), axis=0).reshape(-1, 2)
    else:
        pts = [seg[0][i:i + 2] for i in range(0, len(seg[0]) - 1, 2)]
    return [[float(x), float(y)] for x, y in pts] if len(pts) >= 3 else None


def run_detector(svc, ds, ids: list[int], ref_ids: list[int], opts: set[str], k: int) -> tuple[list[dict], list[float]]:
    # ALL class names of the dataset are prompts (80 for COCO, as in the standard benchmark),
    # not only those that happen to occur in the subset: absent classes can cause false positives too.
    cats = sorted(ds.coco.dataset["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    keep = list(range(len(cats)))  # class searched -> index into cats
    kw: dict = {"tiles": "tiles" in opts}
    if "syn" in opts:
        syn = load_synonyms(ds.name)
        kw["synonyms"] = [syn.get(n, []) for n in names]
    if "examples" in opts:
        ex = pick_examples(ds, ref_ids, cats, k)
        keep = sorted(ex)  # classes without any example cannot be searched this way
        kw["embeddings"] = svc.example_embeddings([names[c] for c in keep], {i: ex[c] for i, c in enumerate(keep)})
        log.info("  %s: examples for %d/%d classes (k <= %d)", ds.name, len(keep), len(cats), k)
    results, times = [], []
    if "project" in opts:
        from ultralytics import YOLO

        model = YOLO(train_project_model(ds, ref_ids, cats))
        for iid in ids:
            t0 = time.perf_counter()
            r = model.predict(str(ds.image_path(iid)), imgsz=640, conf=EVAL_FLOOR, max_det=100, device="cpu", verbose=False)[0]
            times.append((time.perf_counter() - t0) * 1000)
            for (x1, y1, x2, y2), sc, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                results.append({"image_id": iid, "category_id": cats[int(c)]["id"],
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(sc)})
        return results, times
    for n, iid in enumerate(ids, 1):
        run = svc.detect(ds.image_path(iid), [names[c] for c in keep], conf=EVAL_FLOOR, max_det=100, **kw)
        times.append(run.inference_ms)
        for d in run.detections:
            results.append({"image_id": iid, "category_id": cats[keep[d.class_index]]["id"],
                            "bbox": [float(v) for v in d.box], "score": float(d.score)})
        if n % 25 == 0:
            log.info("  %s: %d/%d images", ds.name, n, len(ids))
    return results, times


def coco_eval(ds, results: list[dict], image_ids: list[int]):
    from pycocotools.cocoeval import COCOeval

    if not results:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        dt = ds.coco.loadRes(results)
        ev = COCOeval(ds.coco, dt, "bbox")
        ev.params.imgIds = image_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev


def per_class_ap(ev, ds) -> list[dict]:
    """AP per class from the accumulated precision array [T, R, K, A, M]."""
    prec = ev.eval["precision"]  # IoU thresholds x recall x classes x area ranges x maxDets
    out = []
    for k, cid in enumerate(ev.params.catIds):
        n_gt = len(ds.coco.getAnnIds(catIds=[cid], imgIds=ev.params.imgIds, iscrowd=False))
        if n_gt == 0:
            continue
        p_all = prec[:, :, k, 0, -1]
        p50 = prec[0, :, k, 0, -1]
        ap = float(np.mean(p_all[p_all > -1])) if (p_all > -1).any() else 0.0
        ap50 = float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else 0.0
        out.append({"category": ds.coco.cats[cid]["name"], "objects": n_gt, "ap50": round(ap50, 4), "ap": round(ap, 4)})
    return out


def save_failures(ds, results: list[dict], image_ids: list[int], model: str, n: int = 4) -> None:
    FAILURES.mkdir(parents=True, exist_ok=True)
    scored = []
    for iid in image_ids:
        gts = ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=[iid], iscrowd=False))
        dets = [r for r in results if r["image_id"] == iid and r["score"] >= APP_THRESHOLD]
        _, _, missed = match_at(gts, dets)
        scored.append((len(missed), iid, dets))
    names = {c["id"]: c["name"] for c in ds.coco.dataset["categories"]}
    for rank, (missed, iid, dets) in enumerate(sorted(scored, key=lambda t: -t[0])[:n], 1):
        if missed == 0:
            break
        img = read_rgb(ds.image_path(iid)).copy()
        scale = max(1.0, max(img.shape[:2]) / 900)
        th = max(1, int(round(2 * scale)))
        for g in ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=[iid], iscrowd=False)):
            x, y, w, h = (int(v) for v in g["bbox"])
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 220, 0), th)
        for d in dets:
            x, y, w, h = (int(v) for v in d["bbox"])
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 40, 40), th)
            cv2.putText(img, f"{names[d['category_id']]} {d['score']:.2f}", (x, max(12, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (255, 40, 40), th, cv2.LINE_AA)
        cv2.putText(img, f"missed {missed} (green = truth, red = detections >= {APP_THRESHOLD})", (8, int(22 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (255, 255, 255), th + 1, cv2.LINE_AA)
        cv2.imwrite(str(FAILURES / f"det_{ds.name}_{rank}_{model.removesuffix('.pt')}.png"),
                    cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def write_csv(path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=DEFAULT_MODELS, help=f"comma-separated (default {DEFAULT_MODELS}; first = the app's)")
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--examples-k", type=int, default=5, help="example boxes per class for ':examples' (default 5)")
    args = ap.parse_args(argv)
    datasets = available_datasets(args.datasets.split(",") if args.datasets else None)
    summary, classes = [], []
    for i, model in enumerate(args.models.split(",")):
        t0 = time.perf_counter()
        _, opts = parse_spec(model)
        svc = None if "project" in opts else load_detector(model)  # "project": trained per dataset below
        log.info("Detector %s loaded in %.1fs", model, time.perf_counter() - t0)
        for name in datasets:
            ds = load_dataset(name)
            ids, ref_ids = split_ids(ds, opts, args.max_images)
            results, times = run_detector(svc, ds, ids, ref_ids, opts, args.examples_k)
            ev = coco_eval(ds, results, ids)
            tp = n_det = n_gt = 0
            for iid in ids:
                gts = ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=[iid], iscrowd=False))
                dets = [r for r in results if r["image_id"] == iid and r["score"] >= APP_THRESHOLD]
                t, d, _ = match_at(gts, dets)
                tp, n_det, n_gt = tp + t, n_det + d, n_gt + len(gts)
            summary.append({
                "model": model, "dataset": name, "images": len(ids), "objects": n_gt,
                "classes": len(ds.coco.dataset["categories"]),
                "map50": round(float(ev.stats[1]), 4) if ev else 0.0,
                "map50_95": round(float(ev.stats[0]), 4) if ev else 0.0,
                "precision_at_0.30": round(tp / n_det, 3) if n_det else 0.0,
                "recall_at_0.30": round(tp / n_gt, 3) if n_gt else 0.0,
                "infer_ms_median": round(float(np.median(times)), 1),
            })
            log.info("%s", summary[-1])
            if ev:
                classes += [{"model": model, "dataset": name, **c} for c in per_class_ap(ev, ds)]
            if i == 0:
                save_failures(ds, results, ids, model.replace(":", "-").replace("+", "-"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / "detector_summary.csv", merge_rows(RESULTS / "detector_summary.csv", summary))
    write_csv(RESULTS / "detector_per_class.csv", merge_rows(RESULTS / "detector_per_class.csv", classes))


if __name__ == "__main__":
    main()
