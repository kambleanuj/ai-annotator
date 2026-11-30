"""Interactive segmentation quality of the SAM models, with a simulated user.

Protocol (standard for interactive segmentation, e.g. RITM / SimpleClick):
  click 1   positive, at the point inside the object farthest from its boundary;
  click k   look at the errors of the current result: missed object pixels
            (false negatives) and wrongly included pixels (false positives).
            Click at the point deepest inside the larger error region:
            positive if it was missed, negative if it was wrongly included.
  up to 20 clicks.

Measured on the POLYGON the app would save (mask -> polygon, exactly as in the
editor), i.e. what a user really gets; the raw mask IoU is reported too.

Per dataset and model: mean IoU after 1 / 3 / 5 clicks, NoC@85 / NoC@90 (clicks
needed to reach IoU 0.85 / 0.90; 20 if never), share of objects that never
reach 0.85, IoU from a box prompt (the ground-truth box), and timing.

Simulated manual effort (supporting evidence, brief 6.3): for every object the
fewest polygon vertices a person must click to outline it with IoU >= 0.85 / 0.90
(Douglas-Peucker simplification of the true outline at decreasing tolerance).

Objects: not crowd, area >= 32 x 32 px (COCO's "medium and large"), at most 5
random objects per image (fixed seed). Smaller objects are reported separately
as a limitation, not hidden: see the failure examples.

    docker compose run --rm backend python -m eval.sam_eval
    docker compose run --rm backend python -m eval.sam_eval --models sam2.1_t.pt,mobile_sam.pt --max-images 20
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import time

import cv2
import numpy as np

from eval.common import (
    FAILURES, RESULTS, available_datasets, crop_around, iou, load_dataset, load_sam, log, merge_rows, outline,
    polygon_to_mask, read_rgb, setup_logging,
)

MAX_CLICKS = 20
MIN_AREA = 32 * 32
PER_IMAGE = 5
THRESHOLDS = (0.85, 0.90)
DEFAULT_MODELS = "sam2.1_t.pt,sam2.1_s.pt,mobile_sam.pt"


# ---------- simulated user ----------

def _depth(region: np.ndarray) -> np.ndarray:
    """Distance of each pixel to the nearest pixel outside `region` (image border counts as outside)."""
    padded = np.pad(region.astype(np.uint8), 1)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


def next_click(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float, bool] | None:
    """(x, y, positive) of the next simulated click, or None if the result is perfect."""
    fn = _depth(gt & ~pred)
    fp = _depth(pred & ~gt)
    if max(fn.max(), fp.max()) == 0:
        return None
    positive = fn.max() >= fp.max()
    d = fn if positive else fp
    r, c = np.unravel_index(int(np.argmax(d)), d.shape)
    return c + 0.5, r + 0.5, bool(positive)  # pixel centre, continuous image coordinates


def noc(ious: list[float], thr: float) -> int:
    """Number of clicks to reach `thr` (MAX_CLICKS if never)."""
    return next((k + 1 for k, v in enumerate(ious) if v >= thr), MAX_CLICKS)


# ---------- simulated manual polygon ----------

EPS_LADDER = (64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1.5, 1, 0.5)


def manual_polygon_clicks(gt: np.ndarray, target: float) -> int:
    """Fewest vertices of a hand-drawn outline (all parts) that reaches IoU >= target."""
    contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if cv2.contourArea(c) >= 4 or len(contours) == 1]
    h, w = gt.shape
    best = None
    for eps in EPS_LADDER:  # coarse -> fine: the first that is good enough has the fewest vertices
        polys = [cv2.approxPolyDP(c, eps, True) for c in contours]
        polys = [p for p in polys if len(p) >= 3]
        if not polys:
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, polys, 1)
        best = sum(len(p) for p in polys)
        if iou(m.astype(bool), gt) >= target:
            return best
    return best or 3


# ---------- one object ----------

def simulate(svc, key, path, h: int, w: int, gt: np.ndarray, record: bool = False) -> dict:
    pts: list[list[float]] = []
    labels: list[int] = []
    pred = np.zeros((h, w), bool)
    ious, raw_ious, ms = [], [], []
    embed_ms = None
    history = []
    for _ in range(MAX_CLICKS):
        click = next_click(gt, pred)
        if click is None:  # perfect: remaining clicks keep the same result
            break
        x, y, positive = click
        pts.append([x, y])
        labels.append(int(positive))
        p = svc.predict(key, path, w, h, pts, labels, None)
        embed_ms = embed_ms if embed_ms is not None else p.embed_ms
        pred = polygon_to_mask(p.shape.polygon, h, w) if p.shape else np.zeros((h, w), bool)
        raw = p.mask if p.mask is not None else np.zeros((h, w), bool)
        ious.append(iou(pred, gt))
        raw_ious.append(iou(raw, gt))
        ms.append(p.inference_ms)
        if record:
            history.append((list(pts), list(labels), pred.copy()))
        # Stop early once 0.90 is reached and the 5-click value is known.
        if len(ious) >= 5 and ious[-1] >= THRESHOLDS[-1]:
            break
    last = ious[-1] if ious else 0.0
    ious += [last] * (MAX_CLICKS - len(ious))  # results don't change after the user stops
    raw_ious += [raw_ious[-1] if raw_ious else 0.0] * (MAX_CLICKS - len(raw_ious))
    return {"ious": ious, "raw_ious": raw_ious, "click_ms": ms, "embed_ms": embed_ms, "history": history}


def box_prompt(svc, key, path, h: int, w: int, gt: np.ndarray, bbox) -> tuple[float, float]:
    x, y, bw, bh = bbox
    p = svc.predict(key, path, w, h, [], [], [x, y, x + bw, y + bh])
    pred = polygon_to_mask(p.shape.polygon, h, w) if p.shape else np.zeros((h, w), bool)
    raw = p.mask if p.mask is not None else np.zeros((h, w), bool)
    return iou(pred, gt), iou(raw, gt)


# ---------- runner ----------

def pick_objects(ds, image_id: int, rng: random.Random) -> tuple[list[dict], int]:
    anns = ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=[image_id], iscrowd=False))
    big = [a for a in anns if a["area"] >= MIN_AREA]
    return (rng.sample(big, min(PER_IMAGE, len(big))), len(anns) - len(big))


def evaluate_model(model: str, datasets: list[str], max_images: int | None, failures: bool) -> list[dict]:
    t0 = time.perf_counter()
    svc = load_sam(model)
    log.info("SAM %s loaded in %.1fs", model, time.perf_counter() - t0)
    rows = []
    for name in datasets:
        ds = load_dataset(name)
        cats = {c["id"]: c["name"] for c in ds.coco.dataset["categories"]}
        rng = random.Random(0)
        ids = ds.image_ids[:max_images] if max_images else ds.image_ids
        small = 0
        for n, iid in enumerate(ids, 1):
            info = ds.coco.imgs[iid]
            h, w = info["height"], info["width"]
            path = ds.image_path(iid)
            objs, skipped = pick_objects(ds, iid, rng)
            small += skipped
            for a in objs:
                gt = ds.mask(a)
                if gt.sum() == 0:
                    continue
                key = (iid, f"{name}:{model}")
                sim = simulate(svc, key, path, h, w, gt)
                box_iou, box_raw = box_prompt(svc, key, path, h, w, gt, a["bbox"])
                rows.append({
                    "model": model, "dataset": name, "image": info["file_name"], "ann_id": a["id"],
                    "category": cats.get(a["category_id"], "?"), "area": int(gt.sum()),
                    **{f"iou_{k}": round(sim["ious"][k - 1], 4) for k in range(1, MAX_CLICKS + 1)},
                    "raw_iou_1": round(sim["raw_ious"][0], 4), "raw_iou_3": round(sim["raw_ious"][2], 4),
                    "raw_iou_5": round(sim["raw_ious"][4], 4),
                    "noc85": noc(sim["ious"], 0.85), "noc90": noc(sim["ious"], 0.90),
                    "box_iou": round(box_iou, 4), "box_raw_iou": round(box_raw, 4),
                    "manual_vertices_85": manual_polygon_clicks(gt, 0.85),
                    "manual_vertices_90": manual_polygon_clicks(gt, 0.90),
                    "click_ms": round(statistics.median(sim["click_ms"]), 1) if sim["click_ms"] else None,
                    "embed_ms": round(sim["embed_ms"], 1) if sim["embed_ms"] else None,
                })
            if n % 20 == 0:
                log.info("  %s / %s: %d/%d images, %d objects", model, name, n, len(ids), len(rows))
        log.info("  %s / %s: done (%d small objects < 32x32 px not used)", model, name, small)
        if failures:
            save_failures(svc, ds, [r for r in rows if r["dataset"] == name], model)
    return rows


def save_failures(svc, ds, rows: list[dict], model: str, n: int = 6) -> None:
    """Visualise the objects with the lowest IoU after 3 clicks: green = truth,
    red = result after 3 clicks, dots = clicks (green positive, red negative)."""
    out = FAILURES
    out.mkdir(parents=True, exist_ok=True)
    by_file = {ds.coco.imgs[i]["file_name"]: i for i in ds.image_ids}
    worst = sorted(rows, key=lambda r: r["iou_3"])[:n]
    for rank, r in enumerate(worst, 1):
        iid = by_file[r["image"]]
        info = ds.coco.imgs[iid]
        a = ds.coco.anns[r["ann_id"]]
        gt = ds.mask(a)
        sim = simulate(svc, (iid, "fail"), ds.image_path(iid), info["height"], info["width"], gt, record=True)
        pts, labels, pred = sim["history"][min(2, len(sim["history"]) - 1)]
        img = read_rgb(ds.image_path(iid)).copy()
        outline(img, gt, (0, 220, 0), 2)
        outline(img, pred, (255, 40, 40), 2)
        for (x, y), lab in zip(pts, labels):
            cv2.circle(img, (int(x), int(y)), 6, (0, 200, 0) if lab else (230, 0, 0), -1)
            cv2.circle(img, (int(x), int(y)), 6, (255, 255, 255), 1)
        crop, _ = crop_around(img, a["bbox"])
        cv2.putText(crop, f"{r['category']}  IoU@3={r['iou_3']:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)
        fname = out / f"sam_{ds.name}_{rank}_{model.replace('.pt', '').replace(':', '-')}.png"
        cv2.imwrite(str(fname), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["model"], r["dataset"]), []).append(r)
    for (model, dataset), rs in groups.items():
        mean = lambda k: round(statistics.fmean(r[k] for r in rs), 3)  # noqa: E731
        med = lambda k: round(statistics.median(r[k] for r in rs if r[k] is not None), 1)  # noqa: E731
        out.append({
            "model": model, "dataset": dataset, "objects": len(rs),
            "miou_1": mean("iou_1"), "miou_3": mean("iou_3"), "miou_5": mean("iou_5"),
            "noc85": mean("noc85"), "noc90": mean("noc90"),
            "fail85_pct": round(100 * sum(r["noc85"] == MAX_CLICKS and r["iou_20"] < 0.85 for r in rs) / len(rs), 1),
            "box_iou": mean("box_iou"),
            "raw_miou_1": mean("raw_iou_1"), "raw_miou_5": mean("raw_iou_5"),
            "manual_vertices_85": mean("manual_vertices_85"), "manual_vertices_90": mean("manual_vertices_90"),
            "click_ms_median": med("click_ms"), "embed_ms_median": med("embed_ms"),
        })
    return out


def write_csv(path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_curves(rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(r["model"] for r in rows))
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.6), sharey=True, squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for m in models:
            rs = [r for r in rows if r["model"] == m and r["dataset"] == ds]
            if rs:
                curve = [statistics.fmean(r[f"iou_{k}"] for r in rs) for k in range(1, MAX_CLICKS + 1)]
                ax.plot(range(1, MAX_CLICKS + 1), curve, marker=".", label=m.removesuffix(".pt"))
        ax.axhline(0.85, color="grey", lw=0.8, ls="--")
        ax.set_title(ds)
        ax.set_xlabel("clicks")
        ax.set_xticks([1, 3, 5, 10, 15, 20])
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("mean IoU (saved polygon)")
    axes[0][-1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "sam_iou_vs_clicks.png", dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=DEFAULT_MODELS, help=f"comma-separated (default {DEFAULT_MODELS}; first = the app's)")
    ap.add_argument("--datasets", default=None, help="comma-separated subset of coco,taco,game")
    ap.add_argument("--max-images", type=int, default=None, help="limit per dataset (quick runs)")
    args = ap.parse_args(argv)
    datasets = available_datasets(args.datasets.split(",") if args.datasets else None)
    if not datasets:
        raise SystemExit("No datasets prepared. Run: python -m eval.download_data")
    rows = []
    for i, m in enumerate(args.models.split(",")):
        rows += evaluate_model(m, datasets, args.max_images, failures=(i == 0))
    rows = merge_rows(RESULTS / "sam_objects.csv", rows)  # keep results of other models / datasets
    for r in rows:  # values read back from CSV are strings
        for k, v in r.items():
            if k.startswith(("iou_", "raw_iou_", "box_", "noc", "manual_", "click_ms", "embed_ms", "area")):
                r[k] = float(v) if v not in ("", None) else None
    write_csv(RESULTS / "sam_objects.csv", rows)
    summary = summarize(rows)
    write_csv(RESULTS / "sam_summary.csv", summary)
    plot_curves(rows)
    for s in summary:
        log.info("%s", s)


if __name__ == "__main__":
    main()
