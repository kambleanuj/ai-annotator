"""Benchmark open-vocabulary detectors (used to choose the auto-label model).

For each model: load time, time to encode the class names (text prompts),
inference time per image, and the detections it makes on two sample photos,
using COCO classes AND classes outside COCO (to see if it generalises).

Run inside the backend container:
    docker compose run --rm backend python -m eval.benchmark_detector_speed
Writes eval/results/detector_speed.csv and detector_samples.txt.
"""

import argparse
import csv
import os
import statistics
import time
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
CLASSES = ["person", "bus", "tie", "handbag", "shoe", "window", "street sign"]  # last 3 are not COCO classes


def bench(name: str, images: list[Path], threads: int) -> tuple[dict, list[str]]:
    import torch
    from ultralytics import YOLOE, YOLOWorld
    from ultralytics.utils.downloads import attempt_download_asset

    torch.set_num_threads(threads)
    weights = attempt_download_asset(str(Path(os.environ.get("MODELS_DIR", "/data/models")) / name))
    t0 = time.perf_counter()
    model = (YOLOE if name.startswith("yoloe") else YOLOWorld)(weights)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    model.set_classes(CLASSES)
    set_classes_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    model.set_classes(CLASSES[::-1])  # second call: text model already loaded?
    model.set_classes(CLASSES)
    set_classes_again_s = (time.perf_counter() - t0) / 2

    times, lines = [], [f"== {name}"]
    for img in images:
        model.predict(str(img), imgsz=640, conf=0.05, verbose=False, device="cpu")  # warm-up
        per = []
        for _ in range(3):
            t = time.perf_counter()
            r = model.predict(str(img), imgsz=640, conf=0.05, verbose=False, device="cpu")[0]
            per.append(time.perf_counter() - t)
        times.append(statistics.median(per))
        found = sorted(
            ((CLASSES[int(c)], float(s)) for c, s in zip(r.boxes.cls, r.boxes.conf) if s >= 0.25),
            key=lambda x: -x[1],
        )
        lines.append(f"  {img.name}: " + ", ".join(f"{c} {s:.2f}" for c, s in found))
        lines.append(f"    masks: {r.masks is not None}")
    row = {
        "model": name,
        "load_s": round(load_s, 2),
        "set_classes_first_s": round(set_classes_s, 2),
        "set_classes_again_s": round(set_classes_again_s, 3),
        "infer_ms_median": round(statistics.median(times) * 1000, 1),
        "weights_mb": round(Path(weights).stat().st_size / 1e6, 1),
    }
    return row, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="yolov8s-worldv2.pt,yolov8m-worldv2.pt,yoloe-11s-seg.pt,yoloe-26s-seg.pt")
    args = ap.parse_args()
    from ultralytics.utils import ASSETS

    images = [ASSETS / "bus.jpg", ASSETS / "zidane.jpg"]
    rows, lines = [], []
    for m in args.models.split(","):
        row, sample = bench(m, images, os.cpu_count() or 1)
        print(row, *sample, sep="\n", flush=True)
        rows.append(row)
        lines += sample
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "detector_speed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (RESULTS / "detector_samples.txt").write_text(f"classes: {CLASSES}\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
