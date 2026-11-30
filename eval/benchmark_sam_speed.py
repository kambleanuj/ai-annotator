"""Benchmark SAM-family models on this machine (used to choose the default model).

For each model: load time, image-embedding time (once per image), prompt time
(per click / box, re-using the embedding), peak memory, and a quick sanity
check of 1-click IoU on synthetic shapes with exact ground truth.

Run inside the backend container:
    docker compose run --rm backend python -m eval.benchmark_sam_speed
Writes eval/results/sam_speed.csv and prints a table.
"""

import argparse
import csv
import os
import resource
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

RESULTS = Path(__file__).parent / "results"


def synthetic_scene(w: int = 1280, h: int = 960, seed: int = 0):
    """Textured background with three objects whose masks we know exactly."""
    rng = np.random.default_rng(seed)
    img = rng.integers(60, 120, (h, w, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    shapes = []
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (300, 300), 150, 1, -1)
    shapes.append(("circle", m.copy(), (300, 300), (40, 200, 240)))
    m[:] = 0
    cv2.rectangle(m, (650, 200), (1100, 450), 1, -1)
    shapes.append(("rectangle", m.copy(), (875, 325), (230, 80, 60)))
    m[:] = 0
    cv2.fillPoly(m, [np.array([[400, 850], [700, 550], [1000, 850]])], 1)
    shapes.append(("triangle", m.copy(), (700, 750), (60, 220, 90)))
    for _, mask, _, color in shapes:
        img[mask > 0] = color
    return img, shapes


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KiB


def bench(model_name: str, threads: int, img: np.ndarray, shapes) -> dict:
    import torch
    from ultralytics.models.sam import Predictor, SAM2Predictor
    from ultralytics.utils.downloads import attempt_download_asset

    torch.set_num_threads(threads)  # Ultralytics sets 1 thread on import (training default)
    weights = attempt_download_asset(str(Path(os.environ.get("MODELS_DIR", "/data/models")) / model_name))
    cls = SAM2Predictor if model_name.startswith("sam2") else Predictor
    t0 = time.perf_counter()
    pred = cls(overrides={"model": weights, "task": "segment", "mode": "predict", "imgsz": 1024,
                          "save": False, "verbose": False, "device": "cpu"})
    pred.setup_model(model=None)
    load_s = time.perf_counter() - t0

    embed = []
    for _ in range(3):
        t = time.perf_counter()
        pred.set_image(img)
        embed.append(time.perf_counter() - t)

    click_times, ious = [], []
    for _, mask, (cx, cy), _ in shapes:
        for _ in range(5):
            t = time.perf_counter()
            res = pred(points=[[cx, cy]], labels=[1])
            click_times.append(time.perf_counter() - t)
        ious.append(iou(res[0].masks.data[0].cpu().numpy() > 0.5, mask > 0))

    box_times = []
    for _, mask, _, _ in shapes:
        ys, xs = np.nonzero(mask)
        t = time.perf_counter()
        pred(bboxes=[[xs.min(), ys.min(), xs.max(), ys.max()]])
        box_times.append(time.perf_counter() - t)

    return {
        "model": model_name,
        "threads": threads,
        "load_s": round(load_s, 2),
        "embed_s_median": round(statistics.median(embed), 3),
        "click_ms_median": round(statistics.median(click_times) * 1000, 1),
        "box_ms_median": round(statistics.median(box_times) * 1000, 1),
        "one_click_iou_mean": round(statistics.mean(ious), 3),
        "weights_mb": round(Path(weights).stat().st_size / 1e6, 1),
        "peak_rss_mb": round(peak_rss_mb()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="mobile_sam.pt,sam2.1_t.pt,sam2.1_s.pt")
    ap.add_argument("--threads", default=f"1,{os.cpu_count()}")
    args = ap.parse_args()

    img, shapes = synthetic_scene()
    rows = []
    for threads in [int(t) for t in args.threads.split(",")]:
        for m in args.models.split(","):
            # Separate processes would give cleaner memory numbers; peak RSS is cumulative here.
            r = bench(m, threads, img, shapes)
            print(r, flush=True)
            rows.append(r)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "sam_speed.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
