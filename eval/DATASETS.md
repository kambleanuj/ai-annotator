# Evaluation datasets

The annotation tool is general-purpose: nothing in it is tied to a dataset or a
domain. These three datasets are only **test domains** for the report: they
show how well the AI assistance works on clearly different kinds of images,
including where it fails. Chosen with Anuj on 2026-11-29.

All three are prepared by one script, with fixed random seeds:

```bash
docker compose run --rm backend python -m eval.download_data
```

Each ends up in `eval/data/<name>/` as `images/`, `annotations.json` (COCO
format: boxes + masks) and `sources.csv` (source URL, author and license of
every single image). `eval/data/` is not committed (`.gitignore`).

| | COCO | TACO | Game screenshots |
|---|---|---|---|
| Domain | Everyday photos | Litter in the wild (street, beach, forest) | Rendered games (3D and 2D) with rendering glitches |
| Images used | 100 (random, seed 0) | 100 (random, seed 0) | 88 (9 games, ≤ 10 each) |
| Classes (present in the subset) | 80 (72) | 28 (25) | 4 glitch types |
| Ground truth | Human masks + boxes | Human masks + boxes | **Exact** masks (we draw the glitches) |
| Why | The "easy", familiar domain; reference point | Real use case far from COCO: cluttered backgrounds, crumpled, half-hidden objects with unusual names | Synthetic imagery and objects no model was trained on |

## 1. COCO val2017 (subset)

- **Source:** https://cocodataset.org — images `http://images.cocodataset.org/val2017/`,
  annotations `annotations_trainval2017.zip` (only `instances_val2017.json` is
  read from the zip, via HTTP range requests).
- **Subset:** 100 random images (seed 0) out of the val2017 images that contain
  at least one non-crowd object; all their annotations.
- **License:** annotations CC BY 4.0 (COCO Consortium). Images: Flickr, each
  under its own Creative Commons license, recorded per image in `sources.csv`
  (many are NonCommercial and/or NoDerivatives: they are only used for this
  non-commercial evaluation, never modified or redistributed).
- **Citation:** T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan,
  P. Dollár, C. L. Zitnick. *Microsoft COCO: Common Objects in Context.* ECCV 2014.
  arXiv:1405.0312.
- **Caveat for the report:** COCO-style categories and images are close to
  the detector's training data (YOLO-World is trained on Objects365, GoldG and
  CC3M; GoldG uses Visual Genome / Flickr30k images), so COCO is the
  in-distribution reference, not a zero-shot test.

## 2. TACO — Trash Annotations in Context (subset)

- **Source:** https://github.com/pedropro/TACO, annotations
  `data/annotations.json` pinned to commit `70479ad` (2026-10-20); images from
  `img.tacodataset.org` (640 px versions; full-size images are downscaled to
  640 px on the long side when no 640 px version exists).
- **Subset:** 100 random images (seed 0); polygons and boxes scaled to the
  640 px images.
- **Classes:** TACO's 28 **super-categories** (e.g. "bottle", "can",
  "cigarette") instead of its 60 fine classes ("clear plastic bottle", "other
  plastic bottle", …): they are what a user would type as label names. Two
  names were made readable as text prompts: "Unlabeled litter" → "litter",
  "Plastic glooves" (typo) → "plastic gloves".
- **License:** dataset CC BY 4.0 (Zenodo record 10.5281/zenodo.3587843); code MIT.
- **Citation:** P. F. Proença, P. Simões. *TACO: Trash Annotations in Context
  for Litter Detection.* arXiv:2003.06975, 2020.

## 3. Game screenshots with synthetic glitches

- **Base images:** screenshots of 9 open-source games from Wikimedia Commons
  categories "Screenshots of …": SuperTuxKart, 0 A.D., Minetest, Xonotic,
  Veloren (3D); OpenTTD, Battle for Wesnoth, SuperTux, Freeciv (2D). Only free
  licenses (CC0, CC BY, CC BY-SA, GPL, public domain, …), PNG/JPEG ≥ 800 px
  wide, used at 1280 px width. Up to 10 random files per game (seed 0). The
  chosen files are pinned in `eval/game_sources.json` (title, page, author,
  license), so the set stays the same even if the categories change
  (`--refresh-game-list` re-picks).
- **Glitches** (`eval/glitches.py`): 1–3 per image, non-overlapping, ≥ 32 px
  in both directions, deterministic per image:

  | Class | What it imitates | How it is drawn |
  |---|---|---|
  | missing texture | engine's "texture not found" | magenta/black checkerboard in an irregular polygon |
  | stretched polygon | a vertex flying off ("spiky" mesh) | long thin triangle filled with stretched nearby pixels |
  | corrupted pixels | broken video memory | block of random-coloured 8×8 tiles |
  | flickering stripes | z-fighting | alternating bands of a colour and the inverted image |

  Ground-truth masks are stored as RLE (exact, pixel for pixel).
- **License:** each screenshot keeps its own license and author (in
  `sources.csv` / `game_sources.json`). The glitched images are derivatives:
  if any is shown in the report, credit the author and license of the
  original (CC BY-SA: share-alike).
- **Citation:** Wikimedia Commons, individual files as listed; the games'
  projects (SuperTuxKart, 0 A.D. / Wildfire Games, Minetest/Luanti, Xonotic,
  Veloren, OpenTTD, Battle for Wesnoth, SuperTux, Freeciv).
- **Why synthetic:** exact ground truth with no labelling error and full
  control over glitch types. **GlitchBench** (Taesiri et al., CVPR 2024) was
  considered for real glitch frames but not used: it has no boxes or masks to
  score against.

## Object selection in the evaluation

- **SAM:** non-crowd objects with area ≥ 32 × 32 px (COCO's "medium and
  large"), at most 5 random objects per image (seed 0). Smaller objects are
  counted and reported, and appear among the failure cases.
- **Detector:** all objects; the prompts are **all** class names of the
  dataset (80 / 28 / 4).
