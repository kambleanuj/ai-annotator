"""Effort saved by the AI: manual vs assisted mode, from the app's interaction logs.

Input: the projects of the user test (see eval/USER_STUDY.md), read through the
API: per-image effort (GET /api/projects/{id}/effort.csv) and, for annotation
quality, the saved annotations (GET /api/images/{id}/annotations), compared with
the ground truth of the evaluation datasets (matched by file name).

Per mode, per image: active time, time per object, clicks + key presses per
object, and quality = mean IoU of the ground-truth objects (>= 32 x 32 px; best
one-to-one match; a missed object counts as 0) and recall@0.5. Manual vs
assisted is tested with a two-sided Mann-Whitney U test on the per-image values
(skewed data, no normality assumption), with the rank-biserial effect size.
The aim is to show "faster WITHOUT being worse".

Only images worked on in exactly one mode and with at least one annotation are
used ("mixed" images are skipped).

    docker compose run --rm backend python -m eval.effort_analysis --project 3 --project 4
    (inside the container the API is http://backend:8000; from the host use --url http://localhost:3000)

Writes eval/results/effort_images.csv, effort_summary.csv, effort_by_mode.png.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import urllib.request
from pathlib import Path

import numpy as np

from eval.common import (
    DATA, RESULTS, available_datasets, box_to_mask, iou, load_dataset, log, polygon_to_mask, setup_logging,
)
from eval.stats import mann_whitney_u

MODES = ("manual", "assisted")
MIN_AREA = 32 * 32
METRICS = {  # key: (label, unit, lower is better?)
    "active_s": ("time per image", "s", True),
    "s_per_object": ("time per object", "s", True),
    "actions_per_object": ("clicks + keys per object", "", True),
    "quality_iou": ("quality: mean IoU vs truth", "", False),
    "recall50": ("quality: objects found (IoU >= 0.5)", "", False),
}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 - the app's own API
        return r.read()


def load_effort(url: str, projects: list[int], csv_paths: list[str]) -> list[dict]:
    rows = []
    for pid in projects:
        text = fetch(f"{url}/api/projects/{pid}/effort.csv").decode("utf-8")
        rows += [{**r, "project": pid} for r in csv.DictReader(io.StringIO(text))]
    for p in csv_paths:
        with open(p, newline="", encoding="utf-8") as f:
            rows += [{**r, "project": Path(p).stem} for r in csv.DictReader(f)]
    return rows


# ---------- quality vs ground truth ----------

def gt_index() -> dict[str, tuple[object, int]]:
    """file name -> (dataset, image id) over all prepared evaluation datasets."""
    out = {}
    for name in available_datasets():
        ds = load_dataset(name)
        for iid in ds.image_ids:
            out[Path(ds.coco.imgs[iid]["file_name"]).name] = (ds, iid)
    return out


def annotation_quality(user: list[dict], ds, iid: int) -> tuple[float, float, int]:
    """(mean IoU over ground-truth objects, recall@0.5, number of GT objects).

    Boxes are compared with the true box, polygons with the true mask (a user
    who chose to draw a box is not penalised for not drawing the outline)."""
    info = ds.coco.imgs[iid]
    h, w = info["height"], info["width"]
    gts = [a for a in ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=[iid], iscrowd=False)) if a["area"] >= MIN_AREA]
    if not gts:
        return float("nan"), float("nan"), 0
    gt_masks = [ds.mask(a) for a in gts]
    gt_boxes = [box_to_mask(*a["bbox"], h, w) for a in gts]
    user_masks = [
        polygon_to_mask(u["points"], h, w) if u["type"] == "polygon" else box_to_mask(u["x"], u["y"], u["w"], u["h"], h, w)
        for u in user
    ]
    m = np.zeros((len(gts), len(user)))
    for i in range(len(gts)):
        for j, u in enumerate(user):
            m[i, j] = iou(user_masks[j], gt_masks[i] if u["type"] == "polygon" else gt_boxes[i])
    # Greedy one-to-one matching on the highest IoU first.
    best = np.zeros(len(gts))
    while m.size and m.max() > 0:
        i, j = np.unravel_index(int(np.argmax(m)), m.shape)
        best[i] = m[i, j]
        m[i, :] = 0
        m[:, j] = 0
    return float(best.mean()), float((best >= 0.5).mean()), len(gts)


# ---------- analysis ----------

def per_image(rows: list[dict], url: str | None, with_quality: bool) -> list[dict]:
    index = gt_index() if with_quality else {}
    out = []
    for r in rows:
        ann = float(r["annotations"] or 0)
        if r["mode"] not in MODES or ann <= 0:
            continue
        active = float(r["active_s"] or 0)
        rec = {
            "project": r["project"], "image_id": r["image_id"], "filename": r["filename"], "mode": r["mode"],
            "annotations": int(ann), "active_s": active, "s_per_object": active / ann,
            "actions_per_object": (float(r["clicks"] or 0) + float(r["key_presses"] or 0)) / ann,
            "ai_share": (float(r["ann_sam"] or 0) + float(r["ann_auto"] or 0)) / ann,
            "quality_iou": float("nan"), "recall50": float("nan"), "gt_objects": 0,
        }
        match = index.get(Path(r["filename"]).name)
        if match and url:
            ds, iid = match
            user = json.loads(fetch(f"{url}/api/images/{r['image_id']}/annotations"))["annotations"]
            rec["quality_iou"], rec["recall50"], rec["gt_objects"] = annotation_quality(user, ds, iid)
        out.append(rec)
    return out


def summarize(images: list[dict]) -> list[dict]:
    rows = []
    for key, (label, unit, lower_better) in METRICS.items():
        vals = {m: [r[key] for r in images if r["mode"] == m and not np.isnan(r[key])] for m in MODES}
        row = {"metric": label, "unit": unit}
        for m in MODES:
            v = vals[m]
            row[f"{m}_n"] = len(v)
            row[f"{m}_median"] = round(statistics.median(v), 3) if v else None
            row[f"{m}_mean"] = round(statistics.fmean(v), 3) if v else None
        if vals["manual"] and vals["assisted"]:
            t = mann_whitney_u(vals["assisted"], vals["manual"])
            change = row["assisted_median"] / row["manual_median"] - 1 if row["manual_median"] else float("nan")
            row.update({"assisted_vs_manual": f"{change:+.0%}", "p_value": round(t.p, 4),
                        "effect_r": round(t.r, 3), "test": f"Mann-Whitney U ({t.method})"})
        rows.append(row)
    return rows


def plot(images: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in METRICS if any(not np.isnan(r[k]) for r in images)]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 3.4), squeeze=False)
    for ax, k in zip(axes[0], keys):
        data = [[r[k] for r in images if r["mode"] == m and not np.isnan(r[k])] for m in MODES]
        ax.boxplot(data, tick_labels=list(MODES), showmeans=True)
        label, unit, _ = METRICS[k]
        ax.set_title(label, fontsize=9)
        if unit:
            ax.set_ylabel(unit)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULTS / "effort_by_mode.png", dpi=130)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list({k: None for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="*", help="effort.csv files exported by the app (instead of --project)")
    ap.add_argument("--url", default="http://backend:8000", help="app API base URL")
    ap.add_argument("--project", type=int, action="append", default=[], help="project id (repeatable)")
    ap.add_argument("--no-quality", action="store_true", help="skip the comparison with ground truth")
    args = ap.parse_args(argv)
    if not args.csv and not args.project:
        ap.error("give --project ids or effort CSV files")
    url = args.url.rstrip("/")
    raw = load_effort(url, args.project, args.csv)
    mixed = sum(r["mode"] == "mixed" for r in raw)
    images = per_image(raw, url if args.project else None, not args.no_quality and bool(list(DATA.glob("*/annotations.json"))))
    if not images:
        raise SystemExit("No usable images (need annotations made in manual or assisted mode).")
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / "effort_images.csv", images)
    summary = summarize(images)
    write_csv(RESULTS / "effort_summary.csv", summary)
    plot(images)
    for s in summary:
        log.info("%s", s)
    if mixed:
        log.info("%d image(s) edited in both modes were skipped.", mixed)
    bad = [r["filename"] for r in images if r["mode"] == "manual" and r["ai_share"] > 0]
    if bad:
        log.info("WARNING: manual-mode images containing AI-made annotations (made before logging?): %s", bad[:5])


if __name__ == "__main__":
    main()
