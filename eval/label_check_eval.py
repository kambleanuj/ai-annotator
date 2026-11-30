"""Mistake finder: how many deliberately broken labels does it catch?

Every dataset's ground truth is broken in a known way: 10 % of the objects get
one of three mistakes, in equal shares:
  missed       the annotation is deleted
  wrong_label  its class is changed to a random other class of the dataset
  loose_box    the box is shifted by 30-40 % of its size (IoU with the truth ~0.45-0.55)
The project model (YOLO11n, as in the app, with copy-paste) is trained on the
BROKEN training half, exactly as a user's model would learn from their own
mistakes. app.services.label_check then checks
  in-sample:     the broken training half (images the model was trained on;
                 in the app: images marked done before the last training)
  out-of-sample: the broken test half (images marked done after training)
A mistake counts as found if an issue of the right kind points at it (missed:
issue box IoU >= 0.5 with the deleted box). Precision = share of issues that
point at an injected mistake (issues on clean objects can still be real errors
of the original dataset). Reported at several confidence thresholds, plus
"review as many issues as there are mistakes" (recall at that budget).
Writes eval/results/label_check.csv.

    docker compose run --rm backend python -m eval.label_check_eval
"""

from __future__ import annotations

import argparse
import csv
import random
import time

from eval.common import RESULTS, available_datasets, load_dataset, log, setup_logging
from eval.detector_eval import split_ids

RATE = 0.10
KINDS = ("missed", "wrong_label", "loose_box")
THRESHOLDS = [0.3, 0.5, 0.7]
FIELDS = ["dataset", "split", "images", "objects", "mistakes", "min_score", "issues", "found", "recall",
          "precision", "recall_missed", "recall_wrong_label", "recall_loose_box", "recall_at_budget"]


def corrupt(anns: dict[int, list[tuple[int, tuple]]], n_classes: int, seed: int):
    """anns: image -> [(class, box)]. Returns (broken anns, mistakes) where a mistake is
    (image, kind, index into broken list or None, original box)."""
    rng = random.Random(seed)
    objs = [(iid, k) for iid, lst in anns.items() for k in range(len(lst))]
    picked = rng.sample(objs, round(RATE * len(objs)))
    kind_of = {o: KINDS[i % 3] for i, o in enumerate(picked)}
    broken, mistakes = {}, []
    for iid, lst in anns.items():
        out = []
        for k, (c, (x, y, w, h)) in enumerate(lst):
            kind = kind_of.get((iid, k))
            if kind == "missed":
                mistakes.append((iid, kind, None, (x, y, w, h)))
                continue
            if kind == "wrong_label":
                c = rng.choice([j for j in range(n_classes) if j != c]) if n_classes > 1 else c
            elif kind == "loose_box":
                f = rng.uniform(0.3, 0.4) * rng.choice([-1, 1])
                if rng.random() < 0.5:
                    x += f * w
                else:
                    y += f * h
            if kind:
                mistakes.append((iid, kind, len(out), (x, y, w, h)))
            out.append((c, (x, y, w, h)))
        broken[iid] = out
    return broken, mistakes


def score(issues: dict[int, list], mistakes: list, min_score: float) -> dict:
    from app.services.label_check import iou

    flat = [(iid, i) for iid, lst in issues.items() for i in lst if i.score >= min_score]
    hit_issue = set()
    found = {k: 0 for k in KINDS}
    for m_iid, kind, idx, box in mistakes:
        for n, (iid, i) in enumerate(flat):
            if iid != m_iid or i.kind != kind:
                continue
            if (kind == "missed" and iou(i.box, box) >= 0.5) or (kind != "missed" and i.annotation == idx):
                found[kind] += 1
                hit_issue.add(n)
                break
    total = {k: sum(m[1] == k for m in mistakes) for k in KINDS}
    nf = sum(found.values())
    return {"issues": len(flat), "found": nf, "recall": round(nf / max(1, len(mistakes)), 3),
            "precision": round(len(hit_issue) / len(flat), 3) if flat else 0.0,
            **{f"recall_{k}": round(found[k] / max(1, total[k]), 3) for k in KINDS}}


def run(name: str, seed: int) -> list[dict]:
    from ultralytics import YOLO

    from app.services import label_check, project_model

    ds = load_dataset(name)
    test, ref = split_ids(ds, {"project"}, None)
    cats = sorted(ds.coco.dataset["categories"], key=lambda c: c["id"])
    index = {c["id"]: i for i, c in enumerate(cats)}

    def gt(ids):
        return {iid: [(index[a["category_id"]], tuple(a["bbox"]))
                      for a in ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=[iid], iscrowd=False))] for iid in ids}

    broken_ref, m_ref = corrupt(gt(ref), len(cats), seed)
    broken_test, m_test = corrupt(gt(test), len(cats), seed + 1)

    import tempfile
    from pathlib import Path

    samples = [project_model.Sample(ds.image_path(iid), ds.coco.imgs[iid]["width"], ds.coco.imgs[iid]["height"],
                                    [(c, *b) for c, b in broken_ref[iid]]) for iid in ref]
    root = Path(tempfile.mkdtemp(prefix=f"check-{name}-"))
    data = project_model.write_dataset(samples, [c["name"] for c in cats], root / "dataset",
                                       polygons=project_model.COPY_PASTE > 0)
    res = project_model.train(data, root / "runs", project_model.epochs_for(len(samples)),
                              copy_paste=project_model.COPY_PASTE)
    model = YOLO(res["weights"])
    log.info("  %s: trained on broken labels (val mAP@0.5 %.3f)", name, res["map50"])
    rows = []
    for split, broken, mistakes in (("in-sample", broken_ref, m_ref), ("out-of-sample", broken_test, m_test)):
        issues = {}
        for iid, anns in broken.items():
            r = model.predict(str(ds.image_path(iid)), imgsz=640, conf=0.1, max_det=100, device="cpu", verbose=False)[0]
            preds = [(int(c), float(s), (x1, y1, x2 - x1, y2 - y1)) for (x1, y1, x2, y2), s, c
                     in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
            issues[iid] = label_check.find_issues(anns, preds, min_score=min(THRESHOLDS))
        # Budget: review the N most confident issues, N = number of mistakes.
        ranked = sorted(((i.score, iid, i) for iid, lst in issues.items() for i in lst), key=lambda t: -t[0])
        cut = ranked[len(mistakes) - 1][0] if len(ranked) >= len(mistakes) and mistakes else 0.0
        at_budget = score(issues, mistakes, cut)["recall"] if mistakes else 0.0
        for t in THRESHOLDS:
            rows.append({"dataset": name, "split": split, "images": len(broken),
                         "objects": sum(len(v) for v in broken.values()), "mistakes": len(mistakes),
                         "min_score": t, **score(issues, mistakes, t), "recall_at_budget": at_budget})
            log.info("  %s %-13s >=%.1f: %d issues, found %d/%d (recall %.2f, precision %.2f)", name, split, t,
                     rows[-1]["issues"], rows[-1]["found"], len(mistakes), rows[-1]["recall"], rows[-1]["precision"])
    return rows


def save(rows: list[dict]) -> None:
    path = RESULTS / "label_check.csv"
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
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    for name in available_datasets(args.datasets.split(",") if args.datasets else None):
        save(run(name, args.seed))


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    log.info("Done in %.1f min", (time.perf_counter() - t0) / 60)
