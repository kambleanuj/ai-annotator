"""Prepare the two image sets for the manual-vs-assisted user test (see eval/USER_STUDY.md).

Takes images from the prepared evaluation datasets (so the result can be
compared with ground truth), the same number from every domain, and splits them
into set A and set B with a similar number of objects: images are sorted by
object count and each consecutive pair is split randomly between A and B.

    docker compose run --rm backend python -m eval.user_study --per-domain 5

Writes eval/user_study/set_A.zip, set_B.zip (upload them as-is in the app),
labels.txt (import in the Labels tab) and sets.csv (which image is where).
"""

from __future__ import annotations

import argparse
import csv
import random
import zipfile

from eval.common import EVAL_DIR, available_datasets, load_dataset, log, setup_logging

OUT = EVAL_DIR / "user_study"
MIN_AREA = 32 * 32


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-domain", type=int, default=5, help="images per domain PER SET (default 5)")
    ap.add_argument("--max-objects", type=int, default=8, help="skip images with more objects (keeps sessions short)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)
    OUT.mkdir(exist_ok=True)
    sets: dict[str, list[tuple[str, str, object]]] = {"A": [], "B": []}
    labels: list[str] = []
    for name in available_datasets():
        ds = load_dataset(name)
        counts = []
        for iid in ds.image_ids:
            n = sum(a["area"] >= MIN_AREA for a in ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=[iid], iscrowd=False)))
            if 1 <= n <= args.max_objects:
                counts.append((n, iid))
        chosen = sorted(rng.sample(counts, min(2 * args.per_domain, len(counts))))
        for k in range(0, len(chosen) - 1, 2):
            pair = [chosen[k][1], chosen[k + 1][1]]
            rng.shuffle(pair)
            for s, iid in zip("AB", pair):
                sets[s].append((name, ds.coco.imgs[iid]["file_name"], ds.image_path(iid)))
        # Labels: only the classes that occur in the chosen images (a short list
        # is quicker to use, and it is what auto-label searches for).
        for _, iid in chosen:
            for a in ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=[iid], iscrowd=False)):
                nm = ds.coco.cats[a["category_id"]]["name"]
                if a["area"] >= MIN_AREA and nm not in labels:
                    labels.append(nm)
    with open(OUT / "sets.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "dataset", "file"])
        for s, items in sets.items():
            for name, file, path in items:
                w.writerow([s, name, file])
            with zipfile.ZipFile(OUT / f"set_{s}.zip", "w", zipfile.ZIP_STORED) as z:
                for _, file, path in items:
                    z.write(path, arcname=path.name)
    (OUT / "labels.txt").write_text("\n".join(labels) + "\n")
    log.info("set A: %d images, set B: %d images, %d labels -> %s", len(sets["A"]), len(sets["B"]), len(labels), OUT)


if __name__ == "__main__":
    main()
