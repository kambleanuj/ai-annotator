"""CLIP features: label suggestion, text image search, near-duplicate detection.

1. Label suggestion (app.services.label_suggest): for every true box of the test
   half, which label does the crop get? top-1 / top-3 accuracy for
     names only (zero-shot), names + K examples per label from the other half
     (Tip-Adapter style, several weights ALPHA), examples only, and the weight the
     app would choose by leave-one-out on those K examples ("auto per project").
2. Text search: query "a photo of <class>." over all images of the dataset;
   precision@10 and average precision for classes in >= 3 images, vs the
   share of images that contain the class (a random order's precision).
3. Near-duplicates: cosine similarity between each image and an edited copy
   (resized to 50 %, JPEG quality 40, 5 % crop, brighter) vs between different
   images of the same dataset; picks the threshold for the app.
Writes eval/results/label_suggest.csv, text_search.csv, near_duplicates.csv,
near_duplicate_thresholds.csv.

    docker compose run --rm backend python -m eval.clip_eval
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import time

import numpy as np
from PIL import Image, ImageEnhance

from eval.common import RESULTS, available_datasets, load_dataset, log, setup_logging
from eval.detector_eval import split_ids

K = 10
ALPHAS = [0, 5, 10, 20, 40, 80]
DUP_GRID = [0.85, 0.88, 0.90, 0.92, 0.94, 0.96]
MAX_TEST_BOXES = 600
MIN_SIDE = 16


def write(name: str, rows: list[dict]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info("Wrote %s", RESULTS / name)


def crops(ds, anns: list[dict], clip) -> np.ndarray:
    from app.services.clip_embed import crop

    pics, cache = [], {}
    for a in anns:
        iid = a["image_id"]
        if iid not in cache:
            cache.clear()
            cache[iid] = Image.open(ds.image_path(iid)).convert("RGB")
        pics.append(crop(cache[iid], tuple(a["bbox"])))
    return clip.embed_pil(pics)


def label_suggestion(ds, clip, rng) -> list[dict]:
    from app.services.clip_embed import label_text_embeddings
    from app.services.label_suggest import EXAMPLES_ONLY, choose_alpha, label_probs

    test, ref = split_ids(ds, {"project"}, None)
    cats = sorted(ds.coco.dataset["categories"], key=lambda c: c["id"])
    index = {c["id"]: i for i, c in enumerate(cats)}

    def anns(ids):
        return [a for a in ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=ids, iscrowd=False))
                if min(a["bbox"][2], a["bbox"][3]) >= MIN_SIDE]

    test_anns = anns(test)
    if len(test_anns) > MAX_TEST_BOXES:
        test_anns = rng.sample(test_anns, MAX_TEST_BOXES)
    test_anns.sort(key=lambda a: a["image_id"])
    by_class: dict[int, list] = {}
    for a in anns(ref):
        by_class.setdefault(index[a["category_id"]], []).append(a)
    ex = sorted([a for lst in by_class.values() for a in rng.sample(lst, min(K, len(lst)))], key=lambda a: a["image_id"])
    text = label_text_embeddings(clip, [(c["name"], []) for c in cats])
    q, e = crops(ds, test_anns, clip), crops(ds, ex, clip)
    el = np.array([index[a["category_id"]] for a in ex])
    truth = np.array([index[a["category_id"]] for a in test_anns])
    auto = choose_alpha(text, e, el)  # what the app picks from these examples alone
    auto_kw = dict(alpha=1, use_text=False) if auto == EXAMPLES_ONLY else dict(alpha=auto)
    auto_name = "examples only" if auto == EXAMPLES_ONLY else f"alpha {auto:g}"
    variants = [("names only", dict(alpha=0)), *[(f"names + examples, alpha {a}", dict(alpha=a)) for a in ALPHAS if a],
                ("examples only", dict(alpha=1, use_text=False)), (f"auto per project ({auto_name})", auto_kw)]
    rows = []
    for vname, kw in variants:
        probs = np.stack([label_probs(c, text, None if kw.get("alpha") == 0 else e, el, **kw) for c in q])
        top = np.argsort(-probs, 1)
        rows.append({"dataset": ds.name, "variant": vname, "boxes": len(q), "classes": len(cats),
                     "classes_with_examples": len(by_class), "k": K,
                     "top1": round(float((top[:, 0] == truth).mean()), 4),
                     "top3": round(float((top[:, :3] == truth[:, None]).any(1).mean()), 4)})
        log.info("  %s %-30s top-1 %.3f top-3 %.3f", ds.name, vname, rows[-1]["top1"], rows[-1]["top3"])
    return rows


def search_and_dups(ds, clip, rng) -> tuple[list[dict], list[dict], list[dict]]:
    from app.services.clip_embed import label_text_embeddings

    ids = list(ds.image_ids)
    imgs = clip.embed_pil([Image.open(ds.image_path(i)) for i in ids])
    cats = sorted(ds.coco.dataset["categories"], key=lambda c: c["id"])
    srows = []
    for c in cats:
        has = np.array([bool(ds.coco.getAnnIds(imgIds=[i], catIds=[c["id"]], iscrowd=False)) for i in ids])
        if has.sum() < 3:
            continue
        t = label_text_embeddings(clip, [(c["name"], [])])[0]
        order = np.argsort(-(imgs @ t))
        rel = has[order]
        prec = np.cumsum(rel) / np.arange(1, len(rel) + 1)
        srows.append({"dataset": ds.name, "query": c["name"], "images_with_class": int(has.sum()), "images": len(ids),
                      "p_at_10": round(float(rel[:10].mean()), 3), "ap": round(float((prec * rel).sum() / rel.sum()), 3),
                      "random_precision": round(float(has.mean()), 3)})
    # Near-duplicates: an edited copy of 60 images.
    sample = rng.sample(range(len(ids)), min(60, len(ids)))
    edited = []
    for k in sample:
        im = Image.open(ds.image_path(ids[k])).convert("RGB")
        w, h = im.size
        im = im.crop((int(0.05 * w), int(0.05 * h), w, h)).resize((w // 2, h // 2))
        im = ImageEnhance.Brightness(im).enhance(1.15)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=40)
        edited.append(Image.open(io.BytesIO(buf.getvalue())))
    ed = clip.embed_pil(edited)
    same = np.array([float(ed[j] @ imgs[k]) for j, k in enumerate(sample)])
    sims = imgs @ imgs.T
    diff = sims[np.triu_indices(len(ids), 1)]
    grid = [{"dataset": ds.name, "threshold": t, "copies_found": round(float((same >= t).mean()), 3),
             "false_pairs": int((diff >= t).sum()), "pairs_checked": len(diff)} for t in DUP_GRID]
    return srows, grid, [{"dataset": ds.name, "kind": "edited copy", "pairs": len(same), "min": round(float(same.min()), 4),
                    "median": round(float(np.median(same)), 4), "max": round(float(same.max()), 4)},
                   {"dataset": ds.name, "kind": "different images", "pairs": len(diff), "min": round(float(diff.min()), 4),
                    "median": round(float(np.median(diff)), 4), "max": round(float(diff.max()), 4)}]


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=None)
    args = ap.parse_args(argv)
    from app.services.clip_embed import get_clip

    clip = get_clip()
    lrows, srows, drows, grows = [], [], [], []
    for name in available_datasets(args.datasets.split(",") if args.datasets else None):
        ds = load_dataset(name)
        lrows += label_suggestion(ds, clip, random.Random(0))
        s, g, d = search_and_dups(ds, clip, random.Random(0))
        srows += s
        drows += d
        grows += g
        for r in g:
            log.info("  %s duplicates >= %.2f: copies found %.2f, false pairs %d", name, r["threshold"],
                     r["copies_found"], r["false_pairs"])
        for r in d:
            log.info("  %s %-16s cosine min %.3f median %.3f max %.3f", name, r["kind"], r["min"], r["median"], r["max"])
        log.info("  %s text search: mean P@10 %.3f, mAP %.3f (random %.3f)", name, np.mean([r["p_at_10"] for r in s]),
                 np.mean([r["ap"] for r in s]), np.mean([r["random_precision"] for r in s]))
    write("label_suggest.csv", lrows)
    write("text_search.csv", srows)
    write("near_duplicates.csv", drows)
    write("near_duplicate_thresholds.csv", grows)


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    log.info("Done in %.1f min", (time.perf_counter() - t0) / 60)
