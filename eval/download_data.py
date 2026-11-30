"""Download and prepare the three evaluation datasets (see eval/DATASETS.md).

    docker compose run --rm backend python -m eval.download_data            # all three
    docker compose run --rm backend python -m eval.download_data --only taco

Result: eval/data/<coco|taco|game>/{images/, annotations.json, sources.csv}.
Every subset is drawn with a fixed random seed, so the same images come out
every time (as long as the sources don't change; the game screenshot list is
pinned in eval/game_sources.json).

  coco  100 random images of COCO val2017 that contain at least one object.
        Only the 25 MB annotation file is read out of the 241 MB zip (HTTP
        range requests), then the 100 images are fetched one by one.
  taco  100 random TACO images, 640 px versions; polygons scaled to match.
        Classes = TACO's 28 super-categories (readable names for text prompts).
  game  ~80 screenshots of 9 open-source games from Wikimedia Commons (free
        licenses only) with 1-3 synthetic glitches each (eval/glitches.py).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from eval.common import DATA, EVAL_DIR, log, setup_logging

# Generic client name (no personal details), as Wikimedia's API policy asks for a descriptive User-Agent.
UA = "ai-annotator-eval/0.1 (university course project; Python urllib)"
SEED = 0

COCO_ANN_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_MEMBER = "annotations/instances_val2017.json"
TACO_COMMIT = "70479ad9adc3da971a8ae75ac97eb1026910eec7"  # pinned for reproducibility
TACO_ANN = f"https://raw.githubusercontent.com/pedropro/TACO/{TACO_COMMIT}/data/annotations.json"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
GAME_CATEGORIES = [  # 3D and 2D, different art styles
    "Screenshots of SuperTuxKart", "Screenshots of 0 A.D.", "Screenshots of Minetest", "Screenshots of Xonotic",
    "Screenshots of Veloren", "Screenshots of OpenTTD", "Screenshots of Battle for Wesnoth",
    "Screenshots of SuperTux", "Screenshots of Freeciv",
]
FREE_LICENSES = ("CC0", "CC BY", "Public domain", "GPL", "LGPL", "ZLIB", "MIT", "Attribution")
GAME_SOURCES = EVAL_DIR / "game_sources.json"


# ---------- HTTP ----------

def http_get(url: str, headers: dict | None = None, tries: int = 7) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (fixed https/http sources)
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            retry_after = e.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isdigit() else 15 * 2**attempt  # honour the server's wish
        except urllib.error.URLError:
            if attempt == tries - 1:
                raise
            wait = 15 * 2**attempt
        log.info("  retrying in %ss: %s", wait, url)
        time.sleep(wait)
    raise RuntimeError("unreachable")


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file via HTTP Range requests.

    zipfile only needs the central directory (end of the file) and the one
    member we want, so this reads ~25 MB instead of downloading 241 MB."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
            if r.headers.get("Accept-Ranges") != "bytes":
                raise OSError("server does not support range requests")
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = http_get(self.url, {"Range": f"bytes={self.pos}-{end}"})
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def read_zip_member(url: str, member: str) -> bytes:
    try:
        f = io.BufferedReader(RangeFile(url), buffer_size=8 * 1024 * 1024)
        with zipfile.ZipFile(f) as z:
            return z.read(member)
    except OSError as e:
        log.info("  range requests failed (%s); downloading the whole zip", e)
        with zipfile.ZipFile(io.BytesIO(http_get(url))) as z:
            return z.read(member)


# ---------- images ----------

def save_image(data: bytes, path: Path, expect: tuple[int, int] | None = None) -> tuple[int, int]:
    """Store an image without EXIF orientation.

    The ground truth of these datasets refers to the pixels as stored, while the
    app applies EXIF rotation on upload, so an orientation tag would put every
    annotation in the wrong place. Re-encode only when such a tag exists."""
    im = Image.open(io.BytesIO(data))
    size = im.size
    if expect is not None and size != expect:
        raise ValueError(f"size {size} != expected {expect}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if im.getexif().get(274, 1) != 1 or im.mode not in ("RGB", "L"):
        im.convert("RGB").save(path, quality=95)
    else:
        path.write_bytes(data)
    return size


def write_sources(root: Path, rows: list[dict]) -> None:
    with open(root / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def finish(root: Path, coco: dict, sources: list[dict]) -> None:
    (root / "annotations.json").write_text(json.dumps(coco))
    write_sources(root, sources)
    log.info("  %s: %d images, %d annotations, %d categories", root.name,
             len(coco["images"]), len(coco["annotations"]), len(coco["categories"]))


# ---------- COCO ----------

def prepare_coco(n: int) -> None:
    root = DATA / "coco"
    log.info("COCO val2017: reading %s from the annotation zip", COCO_MEMBER)
    full = json.loads(read_zip_member(COCO_ANN_ZIP, COCO_MEMBER))
    with_objects = sorted({a["image_id"] for a in full["annotations"] if not a["iscrowd"]})
    chosen = sorted(random.Random(SEED).sample(with_objects, n))
    keep = set(chosen)
    imgs = {i["id"]: i for i in full["images"]}
    licenses = {lic["id"]: lic for lic in full["licenses"]}
    sources = []
    for k, iid in enumerate(chosen, 1):
        im = imgs[iid]
        path = root / "images" / im["file_name"]
        if not path.exists():
            save_image(http_get(im["coco_url"]), path, (im["width"], im["height"]))
        lic = licenses.get(im["license"], {})
        sources.append({"file": im["file_name"], "source": im["coco_url"], "original": im.get("flickr_url", ""),
                        "author": "", "license": lic.get("name", ""), "license_url": lic.get("url", "")})
        if k % 25 == 0:
            log.info("  %d/%d images", k, n)
    coco = {
        "info": {"description": f"COCO val2017, random subset of {n} images (seed {SEED})"},
        "licenses": full["licenses"],
        "images": [imgs[i] for i in chosen],
        "annotations": [a for a in full["annotations"] if a["image_id"] in keep],
        "categories": full["categories"],
    }
    finish(root, coco, sources)


# ---------- TACO ----------

def _taco_supercategories(cats: list[dict]) -> tuple[list[dict], dict[int, int]]:
    """TACO's 60 fine classes -> its 28 super-categories, with readable names
    (they become text prompts for the open-vocabulary detector)."""
    rename = {"Unlabeled litter": "litter", "Plastic glooves": "plastic gloves"}
    names = sorted({c["supercategory"] for c in cats})
    out = [{"id": i + 1, "name": rename.get(nm, nm).lower(), "supercategory": nm} for i, nm in enumerate(names)]
    to_new = {c["id"]: names.index(c["supercategory"]) + 1 for c in cats}
    return out, to_new


def _taco_640(data: bytes) -> bytes:
    """Downscale a full-size TACO image to 640 px on the long side (like its thumbnails).
    Pixels as stored, EXIF ignored: that's what the annotations refer to."""
    im = Image.open(io.BytesIO(data))
    if max(im.size) <= 640:
        return data
    k = 640 / max(im.size)
    out = io.BytesIO()
    im.convert("RGB").resize((round(im.width * k), round(im.height * k)), Image.LANCZOS).save(out, "JPEG", quality=92)
    return out.getvalue()


def prepare_taco(n: int) -> None:
    root = DATA / "taco"
    log.info("TACO: annotations from GitHub (commit %s)", TACO_COMMIT[:7])
    full = json.loads(http_get(TACO_ANN))
    cats, to_new = _taco_supercategories(full["categories"])
    by_img: dict[int, list[dict]] = {}
    for a in full["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    candidates = sorted(i["id"] for i in full["images"] if i["id"] in by_img)
    order = random.Random(SEED).sample(candidates, len(candidates))
    imgs = {i["id"]: i for i in full["images"]}
    images, anns, sources = [], [], []
    for iid in order:
        if len(images) == n:
            break
        im = imgs[iid]
        name = im["file_name"].replace("/", "_")
        path = root / "images" / name
        url = im["flickr_640_url"] or im["flickr_url"]  # some images have no 640 px version
        try:
            data = path.read_bytes() if path.exists() else _taco_640(http_get(url))
            tw, th = Image.open(io.BytesIO(data)).size
        except Exception as e:  # noqa: BLE001 - skip unavailable images, report them
            log.info("  skipped %s (%s)", name, e)
            continue
        sx, sy = tw / im["width"], th / im["height"]
        if abs(sx - sy) > 0.01 * max(sx, sy):  # thumbnail rotated w.r.t. the annotations: unusable
            log.info("  skipped %s (thumbnail orientation differs from annotations)", name)
            continue
        if not path.exists():
            save_image(data, path)
        images.append({"id": iid, "file_name": name, "width": tw, "height": th})
        for a in by_img[iid]:
            seg = [[round(v * (sx if k % 2 == 0 else sy), 2) for k, v in enumerate(poly)] for poly in a["segmentation"]]
            x, y, w, h = a["bbox"]
            anns.append({"id": a["id"], "image_id": iid, "category_id": to_new[a["category_id"]], "iscrowd": 0,
                         "segmentation": seg, "bbox": [x * sx, y * sy, w * sx, h * sy], "area": a["area"] * sx * sy})
        sources.append({"file": name, "source": url, "original": im["flickr_url"],
                        "author": "TACO contributors", "license": "CC BY 4.0",
                        "license_url": "https://creativecommons.org/licenses/by/4.0/"})
        if len(images) % 25 == 0:
            log.info("  %d/%d images", len(images), n)
    coco = {"info": {"description": f"TACO, random subset of {len(images)} images (seed {SEED}), 640 px"},
            "images": images, "annotations": anns, "categories": cats}
    finish(root, coco, sources)


# ---------- game screenshots ----------

def _commons_query(params: dict) -> dict:
    q = {"format": "json", **params}
    return json.loads(http_get(COMMONS_API + "?" + urllib.parse.urlencode(q)))


def _pick_game_sources(per_game: int) -> list[dict]:
    """Choose screenshots from Wikimedia Commons (free licenses, >= 800 px wide)."""
    picked = []
    rng = random.Random(SEED)
    for cat in GAME_CATEGORIES:
        # Thumbnail URLs come for at most 50 files per request: page through with "continue".
        pages, cont = [], {}
        while True:
            d = _commons_query({
                "action": "query", "generator": "categorymembers", "gcmtitle": "Category:" + cat, "gcmtype": "file",
                "gcmlimit": "50", "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": "1280",
                "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist", **cont,
            })
            pages += [p for p in d.get("query", {}).get("pages", {}).values() if "imageinfo" in p]
            if "continue" not in d:
                break
            cont = d["continue"]
            time.sleep(1.0)
        files = []
        for p in pages:
            ii = p["imageinfo"][0]
            meta = ii.get("extmetadata", {})
            lic = meta.get("LicenseShortName", {}).get("value", "")
            if ii["mime"] not in ("image/png", "image/jpeg") or ii["width"] < 800 or not lic.startswith(FREE_LICENSES):
                continue
            files.append({
                "game": cat.removeprefix("Screenshots of "), "title": p["title"], "page": ii["descriptionurl"],
                "url": ii.get("thumburl") or ii["url"], "license": lic,
                "license_url": meta.get("LicenseUrl", {}).get("value", ""),
                # Artist is HTML; keep plain text.
                "author": " ".join(re.sub("<[^>]+>", " ", meta.get("Artist", {}).get("value", "")).split()),
            })
        files.sort(key=lambda f: f["title"])
        picked += rng.sample(files, min(per_game, len(files)))
        time.sleep(1.0)  # be polite to the API
    return picked


def prepare_game(per_game: int, refresh: bool) -> None:
    from pycocotools import mask as mask_utils

    from eval.glitches import GLITCH_TYPES, add_glitches

    root = DATA / "game"
    if refresh or not GAME_SOURCES.exists():
        log.info("Game screenshots: choosing files on Wikimedia Commons")
        GAME_SOURCES.write_text(json.dumps(_pick_game_sources(per_game), indent=1, ensure_ascii=False))
    picked = json.loads(GAME_SOURCES.read_text())
    log.info("Game screenshots: %d files from %s", len(picked), GAME_SOURCES.name)
    cats = [{"id": i + 1, "name": k} for i, k in enumerate(GLITCH_TYPES)]
    images, anns, sources = [], [], []
    clean_dir = DATA / "game_clean"  # downloaded originals (kept so re-runs need no network)
    for k, src in enumerate(picked):
        stem = f"{k:03d}_{src['game'].replace(' ', '_').replace('.', '')}"
        clean = clean_dir / f"{stem}.png"
        if not clean.exists():
            data = http_get(src["url"])
            clean.parent.mkdir(parents=True, exist_ok=True)
            Image.open(io.BytesIO(data)).convert("RGB").save(clean)
            time.sleep(3.0)  # Wikimedia's media servers rate-limit fast scripted downloads
        rgb = np.asarray(Image.open(clean).convert("RGB"))
        out, glitches = add_glitches(rgb, seed=SEED * 10_000 + k)
        name = f"{stem}.png"
        (root / "images").mkdir(parents=True, exist_ok=True)
        Image.fromarray(out).save(root / "images" / name)
        h, w = rgb.shape[:2]
        iid = k + 1
        images.append({"id": iid, "file_name": name, "width": w, "height": h})
        for g in glitches:
            rle = mask_utils.encode(np.asfortranarray(g.mask.astype(np.uint8)))
            x, y, bw, bh = (float(v) for v in mask_utils.toBbox(rle))
            rle["counts"] = rle["counts"].decode("ascii")
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": GLITCH_TYPES.index(g.kind) + 1,
                         "iscrowd": 0, "segmentation": rle, "bbox": [x, y, bw, bh], "area": float(g.mask.sum())})
        sources.append({"file": name, "source": src["url"], "original": src["page"], "author": src["author"],
                        "license": src["license"], "license_url": src["license_url"]})
    coco = {"info": {"description": "Open-source game screenshots (Wikimedia Commons) with synthetic glitches"},
            "images": images, "annotations": anns, "categories": cats}
    finish(root, coco, sources)


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="coco,taco,game", help="comma-separated subset of coco,taco,game")
    ap.add_argument("--n", type=int, default=100, help="images for COCO and TACO (default 100)")
    ap.add_argument("--per-game", type=int, default=10, help="screenshots per game (default 10)")
    ap.add_argument("--refresh-game-list", action="store_true", help="re-pick the Wikimedia files")
    args = ap.parse_args(argv)
    which = args.only.split(",")
    if "coco" in which:
        prepare_coco(args.n)
    if "taco" in which:
        prepare_taco(args.n)
    if "game" in which:
        prepare_game(args.per_game, args.refresh_game_list)


if __name__ == "__main__":
    main()
