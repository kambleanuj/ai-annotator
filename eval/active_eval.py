"""'Label this one next' vs random order: project-model accuracy vs images labelled.

Simulates a user who annotates the training half of a dataset in the order the
app suggests (app.services.next_image: CLIP diversity + project-model
uncertainty) or in random order. After every STEP images the project model is
retrained (as "Retrain automatically" does) and scored on the test half.

Protocol: same split as detector_eval ":project" (every second image is the test
set). Both orders start from the same random first 8 images (the app needs 8
before the first model). Repeated for SEEDS different starts.
Strategies: random, smart (pure next_image ranking) and mixed (what the app
does: smart, then every second pick random from next_image.MIX_AFTER finished
images on). `--strategies mixed` adds only that curve to an existing CSV.
Datasets: games and COCO (on TACO the project model stays near 0 mAP with this
little data, so the order cannot matter).
Writes eval/results/active_learning.csv and active_learning.png.

    docker compose run --rm backend python -m eval.active_eval
"""

from __future__ import annotations

import argparse
import csv
import random
import time

import numpy as np

from eval.common import RESULTS, load_dataset, log, setup_logging
from eval.detector_eval import EVAL_FLOOR, coco_eval, split_ids, train_project_model

STEPS = [8, 16, 24, 32]
SEEDS = [0, 1]
FIELDS = ["dataset", "seed", "strategy", "images", "map50", "map50_95"]


def predict(model, ds, ids: list[int], cats: list[dict]) -> tuple[list[dict], dict[int, list[float]]]:
    results, scores = [], {}
    for iid in ids:
        r = model.predict(str(ds.image_path(iid)), imgsz=640, conf=EVAL_FLOOR, max_det=100, device="cpu",
                          verbose=False)[0]
        scores[iid] = r.boxes.conf.tolist()
        for (x1, y1, x2, y2), sc, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            results.append({"image_id": iid, "category_id": cats[int(c)]["id"],
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(sc)})
    return results, scores


def run(name: str, seeds: list[int], strategies: list[str]) -> list[dict]:
    from ultralytics import YOLO

    from app.services import next_image, project_model
    from app.services.clip_embed import get_clip, image_embeddings

    ds = load_dataset(name)
    test, pool = split_ids(ds, {"project"}, None)
    cats = sorted(ds.coco.dataset["categories"], key=lambda c: c["id"])
    clip = get_clip()
    from PIL import Image

    emb = dict(zip(pool, clip.embed_pil([Image.open(ds.image_path(i)) for i in pool])))
    rows = []

    def train_and_score(chosen: list[int], seed: int, strategy: str):
        model = YOLO(train_project_model(ds, chosen, cats, copy_paste=project_model.COPY_PASTE, outlines=False))
        res, _ = predict(model, ds, test, cats)
        ev = coco_eval(ds, res, test)
        rows.append({"dataset": name, "seed": seed, "strategy": strategy, "images": len(chosen),
                     "map50": round(float(ev.stats[1]), 4) if ev else 0.0,
                     "map50_95": round(float(ev.stats[0]), 4) if ev else 0.0})
        log.info("  %s seed %d %-6s %2d images: mAP@0.5 %.3f", name, seed, strategy, len(chosen), rows[-1]["map50"])
        return model

    for seed in seeds:
        start = random.Random(seed).sample(pool, STEPS[0])
        first = train_and_score(start, seed, "start")
        rows[-1]["strategy"] = "both"  # shared first point of both curves
        for strategy in strategies:
            chosen, model = list(start), first
            rng = random.Random(1000 + seed)
            for target in STEPS[1:]:
                rest = [i for i in pool if i not in chosen]
                k = min(target - len(chosen), len(rest))
                if strategy == "random":
                    picks = rng.sample(rest, k)
                else:
                    _, scores = predict(model, ds, rest, cats)
                    unc = np.array([next_image.uncertainty(scores[i]) for i in rest])
                    order = next_image.rank(np.stack([emb[i] for i in rest]), np.stack([emb[i] for i in chosen]), unc, k,
                                            rng=rng if strategy == "mixed" else None)
                    picks = [rest[j] for j, *_ in order]
                chosen += picks
                model = train_and_score(chosen, seed, strategy)
    return rows


def save(rows: list[dict]) -> None:
    path = RESULTS / "active_learning.csv"
    done = {(r["dataset"], r["strategy"]) for r in rows}
    old = []
    if path.exists():  # keep other datasets' and strategies' rows
        with open(path, newline="") as f:
            old = [r for r in csv.DictReader(f) if (r["dataset"], r["strategy"]) not in done or r["strategy"] == "both"]
    # The shared 8-image start point: keep the one the existing curves started from.
    rows = [r for r in rows if r["strategy"] != "both"
            or not any(o["dataset"] == r["dataset"] and o["seed"] == str(r["seed"]) and o["strategy"] == "both" for o in old)]
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(old + rows)
    plot(old + rows)
    log.info("Wrote %s", path)


def plot(rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 3.6), squeeze=False)
    for ax, d in zip(axes[0], datasets):
        names = {"random": "random order", "smart": "smart only", "mixed": "label this one next (app: smart, then mixed)"}
        for strategy, color in (("random", "#888888"), ("smart", "#1f6feb"), ("mixed", "#1a7f37")):
            if not any(r["dataset"] == d and r["strategy"] == strategy for r in rows):
                continue
            xs = sorted({int(r["images"]) for r in rows if r["dataset"] == d})
            ys = []
            for x in xs:
                v = [float(r["map50"]) for r in rows if r["dataset"] == d and int(r["images"]) == x
                     and r["strategy"] in (strategy, "both")]
                ys.append(np.mean(v) if v else np.nan)
            ax.plot(xs, ys, marker="o", color=color, label=names[strategy])
        ax.set_title(d)
        ax.set_xlabel("images labelled")
        ax.set_ylabel("project model mAP@0.5 (test half)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "active_learning.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default="game,coco")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--strategies", default="random,smart,mixed")
    args = ap.parse_args(argv)
    for name in args.datasets.split(","):
        save(run(name, [int(s) for s in args.seeds.split(",")], args.strategies.split(",")))


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    log.info("Done in %.1f min", (time.perf_counter() - t0) / 60)
