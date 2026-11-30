# Design decisions

For every choice: **what problem it solves for the user** and **why this option
over the alternatives**. Updated in every phase; this file feeds the report.

---

## Phase 1 — Skeleton

### Three services orchestrated by Docker Compose
- **Problem solved:** the app (and its evaluation) must run anywhere with one
  command, `docker compose up`, without installing Python, Node or Postgres.
- **Why:** Compose is the standard for multi-container apps on one machine and
  is required by the brief. Startup order is enforced with health checks
  (`db` healthy → `backend` runs migrations and becomes healthy → `frontend`
  starts), so users never see half-started errors.

### Next.js (TypeScript, App Router) + Tailwind for the frontend
- **Problem solved:** the annotation editor is a highly interactive UI
  (canvas, shortcuts, undo/redo); React's component model and TypeScript's
  types keep that manageable and catch errors before runtime.
- **Why over alternatives:** plain React + Vite would work, but Next.js gives
  routing, a production server and a built-in proxy (`rewrites`) with no extra
  setup. Tailwind avoids writing a separate stylesheet system.
- **Versions:** Next 16.4, React 19.3, TypeScript 5.9 (TypeScript 7, the new
  native compiler, was not chosen yet because Next's type-checking integration
  is built and tested on the 5.x line). ESLint 9.39 rather than 10 because
  `eslint-plugin-react` (used by `eslint-config-next`) declares support only up
  to ESLint 9.

### Same-origin API via a Next.js proxy (`/api/*` → backend)
- **Problem solved:** the browser talks to a single address, so there is no
  CORS configuration and no backend URL to configure on the client.
- **Why:** simpler and safer than exposing the backend to the browser with
  CORS headers. `proxyTimeout` is raised to 120 s because CPU inference (later
  phases) can be slow, and the default would cut requests off at 30 s.

### FastAPI (Python 3.11) for the backend
- **Problem solved:** the AI models (PyTorch / Ultralytics) are Python, so the
  API that calls them at annotation time should be Python too — no separate
  model server is needed.
- **Why over Flask/Django:** automatic request validation with Pydantic types,
  automatic OpenAPI docs (`/api/docs`), and built-in thread-pool execution of
  blocking work.

### PostgreSQL + SQLAlchemy 2 + Alembic
- **Problem solved:** annotations must persist across restarts and support
  concurrent autosaves safely.
- **Why Postgres over SQLite:** a real server DB with proper concurrency and
  JSON support, and it is what the brief specifies. SQLAlchemy is the standard
  Python ORM; Alembic gives versioned, reversible schema migrations so the
  database can evolve phase by phase without losing data.
- **Synchronous (not async) SQLAlchemy:** FastAPI runs plain `def` endpoints
  in a thread pool, so DB calls don't block the server. The sync API is easier
  to read and explain, and the real bottleneck will be model inference, not
  database I/O.
- **Migrations run automatically on container start** (`entrypoint.sh`), so a
  fresh clone needs no manual setup step.
- **Tests check the migrations:** they downgrade/upgrade, and compare the
  migrated schema to the ORM models (`compare_metadata`), so a forgotten
  migration fails the test suite.

### Health endpoint (`GET /api/health`)
- **Problem solved:** Docker uses it to know when the backend is ready; the
  UI uses it to show a clear "backend/database down" message instead of a
  broken page.
- Returns `503` (not a crash) when the database is unreachable, and reports the
  current migration revision to make deployment problems obvious.

### Storage layout
- Uploaded images, thumbnails, cached embeddings and model weights live on
  Docker **named volumes** under `/data` (`media`, `models`); the database
  stores only metadata and annotations. Keeps the DB small and lets image files
  be served directly.

### Non-root containers
- Both images run as an unprivileged user — standard hardening at no cost.

---

## Phase 2 — Projects, labels, image upload

### Labels are per-project rows, never code
- **Problem solved:** the tool must work for any domain, so the user defines the
  classes. A new project starts with **zero** labels; the only built-in data is a
  palette of 20 display *colors* used when the user doesn't pick one.
- Names are trimmed, whitespace-collapsed and unique **case-insensitively**
  per project ("Car" vs "car" would otherwise become two classes in an export).
- `position` gives a stable, user-controlled order. It decides the `1–9`
  shortcuts in the editor and the class index in YOLO exports.
- **Import/export:** JSON (`{"labels":[{"name","color"}]}`) keeps colors and
  round-trips between projects; TXT is one name per line, which is exactly a
  YOLO `classes.txt`, so existing label lists can be reused. Import *merges*
  (existing names are skipped and reported), so it's safe to run twice.

### The "working image": one pixel grid for everything
- **Problem solved:** if the editor, the AI models and the exporter each
  interpreted an image differently (rotation, bit depth), annotations would end
  up in the wrong place. So every upload gets one canonical *working image*, and
  **all coordinates refer to it**.
- **EXIF orientation** is applied once at upload (`ImageOps.exif_transpose`).
  Browsers, Pillow and model libraries disagree on whether to honour the tag,
  so baking it in removes that ambiguity. Tested with orientations 1/3/6/8.
- **16-bit / float images** (medical, scientific) are mapped to 8-bit with a
  0.5–99.5 percentile stretch. Min–max would let a few hot pixels squash the
  contrast; the percentile stretch keeps the visible structure.
- **The original bytes are always kept** (provenance; downloadable via
  `variant=original`). A separate working copy is written **only when needed**
  (rotation, non-8-bit mode, TIFF/BMP, multi-frame), so ordinary photos aren't
  stored twice. JPEG originals → JPEG q95 working copy; everything else →
  lossless PNG.
- Thumbnails: 256 px WebP, so a grid of hundreds of images loads fast.

### Upload behaviour
- **Per-file results** (`created` / `duplicate` / `error` + reason). One broken
  file never fails a batch, and the user sees exactly which file failed and why.
- **Duplicate detection by SHA-256** of the bytes (unique per project). Re-uploading
  a folder doesn't create double work or double-count images in the evaluation.
- **Zip upload:** read straight from FastAPI's temporary upload file (never fully
  in memory); hidden files / `__MACOSX` are skipped silently, non-images are
  reported. Entries are read into memory by content only, never extracted by
  name, so malicious paths (`../../`) are harmless. Limits: 5 000 entries,
  4 GB uncompressed (zip-bomb guard), 100 MB per image, 200 MP per image
  (Pillow decompression-bomb guard).
- Accepted formats: JPG, PNG, WebP (required) plus TIFF and BMP (cheap extras;
  TIFF is common for 16-bit data). Validation is by **decoding the file**, not
  by trusting the extension.
- Upload endpoints are plain `def` functions, so FastAPI runs the CPU-heavy
  decoding in its thread pool and the server stays responsive.
- The frontend uploads **one file per request, 3 in parallel**, with a progress
  bar (XMLHttpRequest, because `fetch` can't report upload progress).

### File storage
- `DATA_DIR/media/project_<id>/{originals,working,thumbs}/<uuid>.<ext>`.
  Random UUID names: no collisions, no user-controlled paths. Files are served
  with `Cache-Control: immutable` because a given URL never changes content.
- Deleting an image or project removes its files; rows are removed by the
  database's `ON DELETE CASCADE`.

### Image status and navigation
- Status (`unlabeled` / `in_progress` / `done`) is stored per image, guarded by
  a CHECK constraint. Project progress = done / total, computed with one
  `GROUP BY` query for the whole project list.
- Prev/next navigation stays **inside the active status filter** (e.g. "only
  unlabeled"), which is how annotators actually work through a dataset.

### nginx gateway as the single entry point
- **Problem found in testing:** the browser reached the backend through the
  Next.js server. Next's built-in `rewrites` copy each request body into memory
  and cut it at **10 MB**, so an ordinary 28 MB photo failed. A custom streaming
  route handler removed the cap, but Next.js still holds the whole body in
  memory (no backpressure): a 1 GB zip crashed a frontend container limited to
  300 MB.
- **Decision:** add a fourth service, `gateway` (nginx 1.30, ~20 MB image), as
  the only port published to the host. `/api/*` goes to FastAPI with
  `proxy_request_buffering off` (true streaming), everything else to Next.js.
- **Measured after the change:** the same 1 GB upload passed with the gateway
  capped at 64 MB (peak 23 MB) and the backend at 400 MB (peak 143 MB); the
  frontend is not involved at all. 28 MB photo ≈ 1.2 s, 70 MB zip ≈ 1.1 s.
- **Why nginx over the alternatives:**
  - *Browser → backend directly with CORS:* works, but needs a public backend
    URL baked into the frontend and CORS config; two origins to explain.
  - *Chunked uploads in the browser:* lots of custom code for a solved problem.
  - *Caddy/Traefik:* would work equally well; nginx is the most widely known
    and its streaming options are explicit one-liners.
- **Side benefits:** one port (3000) for everything, so the backend's port 8000
  no longer clashes with other local services; `client_max_body_size 5g` and
  600 s timeouts (long CPU inference) are set in one obvious place; the gateway
  re-resolves container names (`resolver 127.0.0.11`), so restarting the
  backend doesn't require restarting the gateway.
- Local development without Docker still works: `npm run dev` uses a dev-only
  Next.js rewrite to `BACKEND_URL`.

### Version pins
- NumPy **2.4.6**, not 2.5: NumPy 2.5 requires Python ≥ 3.12 and the brief fixes
  Python 3.11. Pillow 13.0.0.

---

## Phase 3 — Manual annotation editor

### One coordinate convention, converted in one place
- **Problem solved:** off-by-zoom or off-by-rotation bugs silently corrupt a
  dataset. Every stored/exported coordinate is in **working-image pixels**
  (origin top-left, x right, y down; float, rounded to 0.01 px).
- **Frontend:** `lib/geometry.ts` is the only code that converts between
  screen and image coordinates (`screenToImage` / `imageToScreen`). The Konva
  canvas draws all shapes inside one group whose transform *is* the current
  view (scale + offset), so shapes are never converted by hand. Unit-tested
  with Vitest (round trips, zoom-at-cursor, fit, clamping).
- **Verified end to end:** a box dragged in the browser was stored at
  (87.4, 41.85)–(256.6, 211.0); the value computed by hand from the view
  transform was (87.4, 41.9)–(256.6, 211.0).
- **Backend** (`services/geometry.py`) re-validates everything: finite numbers,
  inside the image (0.5 px tolerance, then clamped), polygons ≥ 3 distinct
  points with non-zero area; it recomputes each polygon's bounding box and
  area itself, so exports never depend on client maths.
- **Safety net:** if the loaded image's pixel size differs from the stored
  width/height, the editor refuses to annotate (this caught a real bug, below).

### Why Konva (react-konva)
- **Problem solved:** smooth drawing/dragging of many shapes on large images.
- Konva is a general-purpose 2D canvas library (allowed by the brief), with
  hit-testing, dragging and a generic resize `Transformer`. All annotation
  logic (tools, polygon editing, clamping, history, saving) is our own code.
- Alternatives: plain `<canvas>` (would mean writing hit-testing and dragging
  ourselves); SVG (simple, but slows down with many shapes over a big image).

### Data model: whole-list saves with client-generated ids
- The editor keeps the image's full annotation list; every user action creates
  a new list (immutable data). Saving sends the whole list
  (`PUT /api/images/{id}/annotations`); the server inserts / updates / deletes
  rows to match, in one transaction.
- **Client-generated UUIDs** let undo/redo and autosave refer to the same
  annotation before and after it reaches the server, with no id remapping.
- **Why not one request per edit:** whole-list saves make undo/redo trivially
  consistent with the server (undo is just "save the previous list") and
  remove a whole class of ordering bugs. Lists are small (tens to hundreds of
  shapes), so the payload cost is negligible.
- **Optimistic locking:** each image has `annotation_revision`; a save must
  send the revision it started from, otherwise 409. Two open tabs can't
  silently overwrite each other; the editor stops autosaving and offers Reload.

### Undo/redo
- Snapshot history (`lib/history.ts`, unit-tested): past / present / future
  lists, max 200 steps, a new action clears redo. One entry per user action
  (create, move end, resize end, vertex move end, delete, relabel), not per
  mouse-move, so Ctrl+Z undoes what the user perceives as one step.

### Autosave
- Debounced (800 ms after the last change), one request at a time, changes
  made during a save are saved right after. `flush()` saves immediately and is
  awaited before switching images, marking done, or Ctrl+S. A status pill
  shows Saved / Unsaved / Saving / Failed (with Retry). The browser warns
  before closing a tab with unsaved changes.

### Interaction design
- Tools: Select (V), Box (B), Polygon (P). A new shape stays selected, so the
  user can draw first and then press 1–9 to set its label ("draw, then pick
  the label", like the SAM flow in the brief). The chosen label also becomes
  the default for the next shapes.
- Polygon: click to add points; close by clicking the first point, Enter, or
  double-click; Backspace removes the last point; Esc cancels. Editing:
  drag vertices, click an edge midpoint to insert, Alt/right-click a vertex to
  delete (min. 3).
- Shapes are kept inside the image while dragging (they stop at the border
  instead of being squashed) and boxes can't be resized past it.
- Zoom at cursor (wheel), pan (space+drag, middle-drag, or drag on empty
  area), fit (F). Label names are drawn on each shape at constant screen size.
- Image status follows the work: first annotation → `in_progress`, all
  removed → `unlabeled`; only the user sets `done` (D / button).

### Deleting a label that is in use
- The foreign key `annotations.label_id → labels.id` has **no cascade**: the API
  answers 409 "used by N annotation(s)", the UI asks again, and only then
  deletes them (`?force=true`). Losing annotations is never a side effect.
- The constraint is `DEFERRABLE INITIALLY DEFERRED` (checked at commit). Found
  by the test suite on PostgreSQL: deleting a whole project cascades to its
  labels *and* (via images) to its annotations, and Postgres may check the
  label constraint before the annotations are gone. Deferred checking sees the
  final, consistent state. A regression test covers it.

### Image file caching (bug found during browser testing)
- Image files were served with "cache forever", keyed only by image id. After
  a database reset, ids are reused, and the browser showed the *old* image for
  a new id. Now every file URL carries `?v=<file_version>` (the random UUID
  stem of the stored file); only URLs with the matching token are cached
  forever, anything else is `no-cache`. Regression test included.

---

## Phase 4 — Export

### All format maths in one tested module
- `backend/app/services/export_formats.py` holds every coordinate rule; the
  exporter (`services/exporter.py`) only gathers data and writes files.
  15 unit tests check each rule on a **non-square** image (so an x/y or
  width/height mix-up fails), round trips, clamping and edge cases.

| Format | Box | Units |
|---|---|---|
| COCO | `[x, y, w, h]` (top-left + size) | absolute pixels (float) — identical to our internal convention |
| YOLO | `xc yc w h` (centre + size); seg: `x1 y1 x2 y2 …` | divided by image width (x) / height (y), clamped to 0–1, 6 decimals |
| Pascal VOC | `xmin ymin xmax ymax` | integer, **1-based, inclusive** (official VOC convention): `xmin = round(x)+1`, `xmax = round(x+w)` |

### Format decisions
- **Nothing is silently dropped.** Formats that can't hold an annotation type
  convert it and say so (UI warning + README in the zip): polygons → bounding
  box in YOLO-det/VOC; boxes → 4-corner polygon in YOLO-seg and in COCO's
  `segmentation` field (so every COCO entry also works for mask tools).
- **Class ids follow the user's label order** (YOLO 0…N−1, COCO 1…N), so the
  order shown in the Labels tab is the order in `data.yaml`/`classes.txt`.
- **Exported images are the working images** (EXIF rotation applied, 8-bit),
  because that is the pixel grid all coordinates refer to. A test exports a
  rotated phone photo and checks the image file is upright and matches the
  JSON width/height.
- **Unannotated images are kept** (empty YOLO label file = background image;
  COCO image entry without annotations; VOC XML without objects): negatives
  matter for training.
- **File names:** the original name, sanitised to `[A-Za-z0-9._-]`; a `_<id>`
  suffix is added on collisions (two uploads called `IMG_0001.jpg`).
- **YOLO layout:** Ultralytics structure (`images/train`, `labels/train`,
  `data.yaml` with `path`, `train`, `val`, `names`). Everything is in one
  split and `val` points at `train`; the README says to split as needed.
  `data.yaml` is written with PyYAML so label names with `:` or quotes stay valid.
- **COCO extras:** each annotation carries `attributes: {type, source, uuid}`;
  standard COCO tools ignore unknown keys, but provenance (manual / AI) is kept.
- **Options:** only images marked *done*; with or without image files.

### Verified with independent readers
- COCO zip loaded with **pycocotools** (the reference COCO API): categories,
  boxes, areas and `annToMask` for every annotation. YOLO and VOC files are
  parsed back and converted to pixels: boxes match to 1e-4 px (YOLO) and
  exactly for integer boxes (VOC; sub-pixel boxes within 1 px by design).
- Loading the YOLO export with Ultralytics itself is added in Phase 5, when
  Ultralytics becomes a dependency.

### Streaming large exports
- The zip is written to a temp file on disk (not memory), sent with
  `FileResponse`, and deleted by a background task after sending; leftovers
  from a crash are removed at startup. Images are stored (not re-compressed)
  in the zip — they're already compressed, so this is faster at no size cost.

### Stable annotation order (found while testing exports)
- Annotations saved in one request share a `created_at`, so ordering by it
  was random. New column `annotations.sort_order` = position in the editor's
  list, set on every save (migration `0004`). UI and exports now show
  annotations in the user's order; regression test included.

---

## Phase 5 — AI assist #1: click-to-segment (SAM)

### Model choice: SAM 2.1-tiny by default, configurable
- **Problem solved:** outlining an object by hand takes dozens of clicks; SAM
  turns one click (or a box) into a mask for *any* object in *any* domain,
  with no training and no class list (class-agnostic), which is exactly the
  "generalises to new image types" requirement.
- **Measured on this machine** (CPU in Docker, 12 threads;
  `eval/benchmark_sam_speed.py` → `eval/results/sam_speed.csv`):

  | Model | Embedding (once/image) | Per click | Box | Weights |
  |---|---|---|---|---|
  | MobileSAM | 0.41 s | 48 ms | 48 ms | 41 MB |
  | **SAM 2.1-tiny** | 0.70 s | 50 ms | 51 ms | 78 MB |
  | SAM 2.1-small | 0.80 s | 50 ms | 52 ms | 92 MB |

  All are far below the "well under 2 s per click" target once the embedding
  is cached. SAM 2.1 is the newer architecture (Hiera encoder) and the
  smallest SAM 2 variant is what the brief suggests; MobileSAM is a distilled
  SAM-1 ViT-B. Quality on synthetic shapes was identical (IoU ≈ 0.99), so the
  final choice is made with real data in Phase 9 (all three are evaluated).
- `SAM_MODEL` env var switches models (e.g. `sam2.1_b.pt` on a GPU). The
  default weights are **baked into the image at build time** (works offline);
  others download once into the `models` volume.
- SAM 3 is supported by Ultralytics but its weights require a gated licence
  request, so it can't be part of a one-command setup.

### Embedding cache (the key performance design)
- SAM = heavy **image encoder** (~0.7 s on CPU) + light **prompt decoder**
  (~50 ms). The encoder runs **once per image**; the embedding (≈17 MB for
  SAM 2.1) is kept in an in-memory **LRU cache** (default 12 images, ~200 MB).
  Every click then only runs the decoder.
- The editor calls `POST /sam/prepare` when an image opens and **pre-encodes
  the next image** in the background, so pressing → and clicking is instant.
- Cache key = (image id, file version), the same lesson as the browser-cache bug:
  ids can be reused after a reset.
- Implementation detail: Ultralytics' predictor holds one "current image". To
  switch images without re-encoding we give it the image source again and put
  the cached `features` back (what `set_image` does minus the encoder). Tested
  with a fake predictor that counts encoder runs, and with the real model.
- In memory, not on disk: re-encoding after a restart costs < 1 s per image,
  so disk caching wasn't worth the complexity.

### Non-blocking inference
- Model loaded **once at startup in a background thread**; the API answers
  immediately and `/api/ai/status` reports loading → ready (shown in the editor).
- Endpoints are plain `def`, so FastAPI runs them in its thread pool; a lock
  serialises use of the (not thread-safe) predictor. Saving annotations etc.
  is never blocked by inference.
- **PyTorch threads:** Ultralytics sets PyTorch to **1 thread** on import (a
  training default). We set all cores (`TORCH_THREADS`, default 0 = all):
  embedding 1.0 s → 0.7 s.

### Prompts and results
- Positive clicks, negative clicks (Alt/right-click), box prompt (drag), and
  combinations, all re-sent on every change (SAM is stateless per call).
- A **single click** is ambiguous (part vs whole), so SAM returns 3 candidate
  masks and we keep the one it scores highest (standard SAM practice); with
  more prompts a single mask is requested.
- **Mask → polygon** (`services/mask_utils.py`), decided with measurements on
  real SAM masks:
  - Contours are traced on a 4× upscaled crop, so the polygon sits on pixel
    *edges* (≤ 0.125 px error), not pixel centres (0.5 px, i.e. too small).
  - Simplification tolerance = 0.4 % of the object's size (min 1 px): the bus
    went from 464 to 132 vertices, a person from 284 to 62, for ≤ 0.6 % IoU
    loss vs the mask. Editable instead of cluttered.
  - **Multi-part masks:** one real click produced a person mask in two big
    halves; keeping only the largest part gave **IoU 0.52**. Now specks
    (< 5 % of the largest part) are dropped and the remaining parts are joined
    into one polygon by zero-width bridges (same idea as Ultralytics'
    `merge_multi_segment`); the polygon still covers exactly the mask. Tests
    check IoU > 0.99 by pixel-centre rasterisation.
- The response also gives the tight **box** of the mask and SAM's score.

### Interaction design (Smart tool, key S)
- Click → mask preview (dashed, translucent). Refine with more clicks /
  Alt-clicks, or drag a box. **Press 1–9 to accept it with that label** (one
  keystroke; "the user then picks the label"), Enter = current label, add
  Shift to store the box instead of the polygon, Backspace = undo last prompt,
  Esc = discard. Accepted shapes aren't left selected, so the next 1–9 press
  is for the next object (found while testing: otherwise it relabelled the
  previous one).
- Only the newest answer is shown if the user clicks faster than the server
  responds (request counter).

### Evaluation bookkeeping
- Accepted SAM results are stored with `source = "sam"`,
  `ai_status = "accepted_unchanged"` and SAM's score as `confidence`. Any later
  geometry edit switches them to `"modified"` (`trackAIEdit`, unit-tested); a
  label change does not (for SAM the user always chooses the label).

### Issues found in this phase
- **Ultralytics monkey-patches `PIL.Image.open` process-wide** and, on an
  unidentifiable file, tries to `pip install pi-heif` at runtime. In our
  container that failed with `ModuleNotFoundError`, so a corrupt upload would
  have caused a server error once SAM was loaded. Fixed twice over: image
  validation treats that error as "not an image", and `YOLO_AUTOINSTALL=false`
  stops runtime installs (a server must not modify its own environment).
  Regression test runs validation with the patch active.
- **Privacy:** Ultralytics' anonymous usage analytics (`sync`) is on by
  default; we switch it off at startup.
- **YOLO export bug:** `data.yaml` had `path: .`, which Ultralytics resolves
  against the *working directory*, not the YAML's folder. Removed; a new test
  loads both YOLO exports with Ultralytics' own `check_det_dataset` and
  `YOLODataset` and checks the boxes.
- **Polygon dragging (Phase 3 bug):** the click handler that selects a shape
  stopped the event before it reached the polygon group's drag handler, so
  whole polygons couldn't be moved (boxes could). Fixed and verified in the
  browser.

### Docker image
- PyTorch is installed from the **CPU wheel index** (`TORCH_INDEX_URL` build
  arg; set a CUDA index for a GPU build). Backend image ≈ 2.5 GB instead of
  ~6 GB with the default CUDA wheels; `AI_DEVICE=auto` uses a GPU if present.

---

## Phase 6 — AI assist #2: auto-label from the user's label names

### What it solves
- SAM still needs one click per object. Auto-label proposes **all** objects of
  the project's classes at once, using only the **label names** the user typed
  as text prompts (open-vocabulary detection). No training, no class list in
  the code: the detector's classes are set from the project's labels at
  request time.

### Model choice: YOLO-World v2-s by default, YOLOE configurable
Measured (`eval/benchmark_detector_speed.py` → `eval/results/detector_speed.csv`,
`detector_samples.txt`; CPU, 640 px; prompts = person, bus, tie, handbag,
shoe, window, street sign):

| Model | Inference | Text re-encode | Masks | Found (conf ≥ 0.25) on the 2 sample photos |
|---|---|---|---|---|
| **YOLO-World v2-s** | 213 ms | 2.0 s → 0.08 s with our caching | no | people, bus, tie, **3 shoes** |
| YOLO-World v2-m | 502 ms | 1.7 s | no | + 2nd tie, 4 shoes |
| YOLOE-11s-seg | 243 ms | 0.5 s | yes | people, bus, tie, 1 shoe |
| YOLOE-26s-seg | 253 ms | 0.7 s | yes | people, bus, tie |

- YOLO-World v2-s: the model the brief names, fastest, and the best of the
  small models on the only non-COCO class found (shoe). YOLOE's masks are a
  bonus, but SAM gives better masks anyway, and "accept as mask" uses SAM.
- `DETECTOR_MODEL` switches to YOLOE (e.g. `yoloe-26s-seg.pt`); the code
  handles both (YOLOE polygons are returned too). Both are evaluated in Phase 9.
- **Honest limitation (for the report):** none of the models found "window"
  or "street sign" at ≥ 0.25 although both are visible. Open-vocabulary
  detection generalises to *some* new classes, not all — hence the
  confidence slider, and SAM (class-agnostic) as the always-available fallback.

### Text encoder handling (performance)
- YOLO-World reads label names with CLIP ViT-B/32; Ultralytics reloads CLIP
  on every `set_classes` call (~2 s). We call the model's `set_classes` with
  `cache_clip_model=True` (CLIP stays in memory) and only re-encode when the
  project's label list changes (remembered per label tuple). A warm-up at
  startup loads CLIP, so the user's first run costs ~80 ms of encoding, not 3 s.
- Weights are baked into the image (detector 26 MB + CLIP 338 MB). Ultralytics'
  `weights_dir` is pointed at `/opt/models` via a settings file in
  `YOLO_CONFIG_DIR=/opt/ultralytics`. The CLIP tokenizer package (Ultralytics'
  fork of OpenAI CLIP) is pinned to a commit and installed from GitHub's
  archive URL (no git needed in the image).

### Suggestion review UX
- The server returns all detections with score ≥ 0.05; the **confidence slider**
  (default 0.30, remembered per project in the browser) filters them
  instantly, without re-running the model.
- Suggestions are dashed, translucent boxes with "label score" tags, and are
  **not saved** until accepted. Accept one (✓, Enter, double-click), accept
  all, reject one (✕, Delete) or reject all; Tab cycles through them.
- **Accept as mask** (◪, Shift+Enter): the box is sent to SAM as a box prompt
  and stored as a polygon (the brief's optional refinement). Verified: a person
  box became a 40-vertex SAM polygon.
- Suggestions that duplicate an existing annotation (same label, box IoU > 0.5)
  are hidden, so re-running auto-label doesn't re-propose accepted objects.
- Accepted suggestions: `source = "auto"`, `ai_status = "accepted_unchanged"`,
  `confidence` = detector score. Moving/resizing **or relabelling** them marks
  `"modified"` (for auto-label the label itself was the model's guess).
  Accept/reject counts go to the Phase 7 interaction log.

## Phase 7 — Interaction logging and the manual/assisted mode switch

### What is measured
The effort study needs "how long, and how many actions, does an annotation
cost with and without AI?". One **editing session** = one visit of one image
in the editor. Per session: mode, active time, wall time, clicks, key presses
(auto-repeat and bare modifier keys ignored), shapes drawn by hand, edits,
deletions, undo/redo, SAM prompts and accepts, auto-label runs, suggestions
shown (at the threshold in use, duplicates excluded), accepted and rejected,
and the number of annotations when the session last reported. What happened to
each *final* annotation (`source`, `ai_status`) is already on the annotation
rows (Phases 5–6), so the per-image CSV joins the two.

### Active time, not wall time
`lib/activity.ts` (`ActivityClock`, unit-tested with explicit timestamps):
each user action (pointer down/move, key, wheel) "touches" the clock; the gap
between two actions counts fully up to **30 s** and is capped there (thinking
time counts, a coffee break does not); a hidden tab pauses the clock. Wall
time is logged too, so the threshold can be questioned in the report. 30 s is
a judgement call: long enough to look at an image and decide, short enough
that walking away barely moves the numbers.

### Reporting: idempotent running totals
The browser generates the session id (UUID) and sends **cumulative totals**
with `PUT /api/images/{id}/sessions/{sid}` every 10 s while something changed,
when the tab is hidden and when the editor closes (`fetch(..., {keepalive:
true})` so the last report survives navigation). The server stores the
**maximum** of each counter, so a repeated, lost or out-of-order report
(the closing report racing the periodic one) can never make the log go
backwards — tested. Considered and rejected: an event-per-action log. It
would allow replaying sessions, but needs a much bigger table and an
aggregation step for every analysis; the counters answer the brief's questions
directly. Visits shorter than 1 s with no action are not logged (flicking
through images with → isn't annotation work). Logging failures are silent:
they must never interrupt annotation.

### Manual mode is a project setting, enforced by the server
`projects.annotation_mode` (assisted / manual). In manual mode the editor hides
the Smart tool, auto-label and the AI status chip, ignores S / A, and makes no
AI requests at all (verified in the browser's network log). The three AI
endpoints also answer **403**, so the baseline can't be contaminated by an old
browser tab. The session's mode is fixed when it starts. Per-project rather
than per-user or per-session because the app has no users, and two projects
with the same labels is the simplest clean experiment (one image = one mode).
An image edited in both modes is reported as **mixed** and excluded from the
averages; `eval/effort_report.py` also warns when a manual-mode image contains
AI-made annotations (annotated before logging, or in another mode).

### Outputs
- Export tab → *Interaction log*: per-mode images, sessions, annotations,
  active minutes, seconds per image and per annotation, clicks + keys per
  annotation; buttons for `effort.csv` (per image) and `sessions.csv` (raw).
- `eval/effort_report.py` (standard library only): reads exported CSVs or
  downloads them by project id, prints the comparison and "time / actions
  saved per annotation", writes `eval/results/effort_summary.csv`.

### Verified
Browser test on the Street project: one box drawn, auto-label run (2 shown),
one rejected, one accepted, undo + redo → the logged session showed exactly
`manual_created 1, auto_runs 1, auto_suggested 2, auto_accepted 1,
auto_rejected 1, undos 2`. Switched to manual: no Smart/Auto buttons, S and A
do nothing, no `/ai/*`, `/sam/*` or `/autolabel` requests, `autolabel` via
curl → 403; the session was logged with `mode = manual` and the drawn and
deleted box (`manual_created 1, deletions 1`).

## Phase 8 — Quality checks and polish

### Minimum size: 4 × 4 px, enforced twice
Brief §4.2: reject degenerate annotations. Zero-area and outside-the-image
shapes were already refused since Phase 4; Phase 8 adds a **minimum size**:
both sides of the bounding box ≥ 4 px, and polygons must enclose ≥ 4 px²
(catches "needle" slivers whose box is big enough).
- **Why 4 px:** the brief's example; shapes that small are almost always an
  accidental click or tiny drag, and they carry no useful training signal
  (YOLO's own pipeline filters boxes under 2 px after resizing).
- **Server** (`check_min_size`): the final authority, so bad data never
  reaches an export. Applied only to **new or reshaped** annotations: an image
  that already holds an older tiny shape can still be saved (the editor always
  sends the whole list; rejecting unchanged legacy rows would block all work on
  that image). Tested.
- **Editor** (`lib/quality.ts`, same constant): refuses the shape *before* it
  is added, with the measured size in the message; the resize handles stop at
  4 px; a refused vertex edit snaps the shape back (the canvas remounts that
  shape via a `resetNonce` key, because Konva would otherwise keep the dragged
  position on screen).
- **Auto-label** drops detections under the minimum on the server, since they
  could never be accepted.

### Duplicate warning: shape IoU, warn but never block
After every creation (box, polygon, SAM accept, auto-label accept), each new
annotation is compared with the others of the **same label**. IoU > 0.5 →
both shapes get an amber dashed outline and a bar asks *Same object?* (yes =
remove the new one(s), no / Esc = keep both).
- **Shape IoU, not box IoU:** two people standing close together can have
  boxes that overlap a lot while their polygons barely touch. Box-box IoU is
  exact; when a polygon is involved the intersection is estimated by testing
  64 × 64 points over the overlap of the two bounding boxes (error well under
  1 %, unit-tested against exact values).
- **Warn, don't block:** overlapping same-label objects do exist (crowds,
  stacked items), so the user decides. The bar disappears on its own if either
  annotation is removed (e.g. by undo).
- **Only on creation**, as the brief asks: moving a shape onto another one is a
  deliberate edit and isn't questioned.
- Auto-label suggestions that duplicate an existing annotation were already
  hidden (Phase 6); this check also catches two *accepted* detections that
  overlap each other ("Accept all").

### Clearer loading and error states
- AI requests (SAM prepare / predict, auto-label, mask refinement) now have a
  **timeout** (60–120 s) with a clear message instead of hanging forever.
- After 3 s a **seconds counter** appears ("Segmenting… 5 s (slower than usual;
  the server may be busy)", "Detecting… 5 s"), so a slow CPU never looks like a
  frozen UI. Model loading / preparing / failed states were already shown in
  the AI chip (Phase 5).
- A failed autosave now shows its **reason** under the save pill, next to
  Retry. Failed uploads were already reported per file (Phase 2).

### Verified
148 backend tests (9 new: size rule, legacy rows, resize, tiny detections) and
44 frontend tests (10 new: size, point-in-polygon, shape IoU, duplicates).
In the browser: a second box drawn over a person → "New "person" #3 overlaps
#2 (same label, IoU 0.85). Same object?" with both outlined; *Yes* removed it.
A 3.6 × 57.6 px box at 304 % zoom → "Not added: Box is only 3.62 × 57.64 px;
the minimum is 4 × 4 px." Auto-label still works; no console errors.

## Phase 9 — Evaluation

Everything is reproducible with one command
(`docker compose run --rm backend python -m eval.run_all`); all numbers and
figures are in `eval/results/SUMMARY.md`.

### Datasets: three test domains, not a target domain
The tool is general-purpose; the datasets only test it on clearly different
kinds of images (chosen with Anuj, details in `eval/DATASETS.md`):
COCO val2017 (everyday photos, the familiar reference), TACO (litter in the
wild: cluttered scenes, crumpled objects, unusual class names) and screenshots
of 9 open-source games from Wikimedia Commons with synthetic glitches (exact
ground truth, objects no model was trained on). ~100 images each, fixed seeds,
only free licenses, author/license of every image recorded. TACO's 28
super-categories are used as label names (what a user would type), not its 60
fine classes. GlitchBench was considered but has no boxes or masks to score.

### Evaluate the app's own code path
The scripts call the app's `SamService` and `DetectorService`, not a separate
re-implementation, and SAM is scored on the **polygon the editor would save**
(mask → `mask_to_shape` → raster), so the numbers describe what a user gets.
The raw-mask IoU is reported next to it: the two differ by < 0.01 mIoU, i.e.
the polygon conversion loses almost nothing. Two small backend changes made
this possible: `SamPrediction` also carries the raw mask, and
`DetectorService.detect` accepts a score floor (0.001 for mAP; the app keeps 0.05).

### SAM protocol
Standard simulated user (Xu et al. 2016; RITM): first click at the point
deepest inside the object; each next click at the deepest point of the larger
error region (positive if missed, negative if over-segmented); up to 20 clicks.
Reported: mIoU after 1/3/5 clicks, NoC@85/90, share never reaching 0.85,
box-prompt IoU (true box as prompt), click and encode time. Objects ≥ 32×32 px,
≤ 5 random per image; smaller ones are counted and appear in failure cases.
**Caveat:** COCO's masks are coarse hand-drawn polygons, so even a perfect
segmentation often can't reach IoU 0.90 against them; NoC@90 on COCO says as
much about the ground truth as about SAM.

### Simulated manual effort
For every object, the fewest polygon vertices that outline it with IoU ≥ 0.85
(Douglas–Peucker on the true outline at decreasing tolerance) = the clicks a
*perfect, tireless* human needs. Compared with SAM's NoC@85. This flatters
manual work (real people need more and slower, precise clicks on the edge), so
the "clicks saved" figure is a conservative lower bound.

### Detector protocol
All class names of the dataset as prompts (80 / 28 / 4, as in the standard COCO
benchmark: absent classes can cause false positives too), pycocotools box
mAP@0.5 and mAP@0.5:0.95, per class, plus precision/recall at the app's default
slider value 0.30. **Caveat:** COCO-like data is close to YOLO-World's training
data (Objects365, GoldG), so COCO is the in-distribution reference.

### Models compared
SAM 2.1-tiny (app default), SAM 2.1-small, MobileSAM; YOLO-World v2-s (app
default), YOLO-World v2-m, YOLOE-11s-seg. Results confirm the Phase 5/6
choices: SAM 2.1-s is only marginally better than tiny at ~25 % more encode
time; MobileSAM encodes fastest but needs clearly more clicks on COCO;
YOLO-World v2-m gains ~6 mAP@0.5 points on COCO at ~2× the inference time.

### Effort analysis and user test
`eval/effort_analysis.py` replaces Phase 7's `effort_report.py`: same logs,
plus annotation quality vs ground truth (images matched by file name), a
two-sided Mann–Whitney U test per metric (no normality assumption: annotation
times are skewed) with rank-biserial effect size, and box plots. The test is
implemented in `eval/stats.py` (exact for small samples, normal approximation
with tie correction otherwise; unit-tested against hand-computed values)
instead of adding SciPy (~40 MB). `eval/user_study.py` builds two sets with a
similar number of objects; `eval/USER_STUDY.md` gives a counterbalanced
protocol (4 orders of set × mode). The user test itself needs real people and
is run by Anuj; the pipeline was tested end-to-end on logged sessions.

### Practical notes
- COCO's 241 MB annotation zip is read with HTTP range requests (only the
  25 MB `instances_val2017.json` member is transferred).
- Wikimedia rate-limits scripted downloads: the script sends a descriptive
  generic User-Agent, waits 3 s between files and honours `Retry-After`.
- Images with an EXIF orientation tag are re-saved without it, because the
  ground truth refers to the stored pixels while the app applies EXIF rotation.
- Results merge per (model, dataset), so single datasets or models can be
  re-run without losing the rest.

### Main results (details: `eval/results/SUMMARY.md`)
| | COCO | TACO | Game |
|---|---|---|---|
| SAM 2.1-t mIoU after 1 / 5 clicks | 0.66 / 0.82 | 0.82 / 0.90 | 0.90 / 0.94 |
| SAM clicks to IoU 0.85 vs manual polygon vertices | 5.7 vs 9.1 | 2.8 vs 7.9 | 1.3 vs 4.0 |
| Box-prompt IoU | 0.83 | 0.90 | 0.95 |
| YOLO-World v2-s mAP@0.5 | 0.58 | 0.05 | 0.07 |

- **SAM generalises across domains**: it needs 38–68 % fewer clicks than even
  a perfect manual outliner, on every domain. Game glitches are easiest
  (high-contrast synthetic shapes); COCO is hardest (coarse ground truth,
  occluded objects). Thin "stretched polygon" spikes are its typical failure.
- **Auto-label does not generalise**: good on COCO-like everyday classes, near
  zero on litter (small, crumpled objects; recall 2 % at the 0.30 slider) and
  on glitch concepts ("missing texture" is not something a text-image model
  learned to localise). This is the main limitation to report: on new domains
  the open-vocabulary detector is a starting point at best, while SAM still
  saves most of the work. A practical consequence for users: lower the slider
  or rely on the Smart tool in unfamiliar domains.
- **Finding:** with SAM 2.1-tiny, IoU drops after ~12 clicks on hard COCO
  objects (0.85 → 0.74 at 20), while SAM 2.1-s and MobileSAM stay flat. The
  app re-sends all clicks but not the previous low-resolution mask; feeding it
  back (as in the SAM papers) is the known remedy and a possible improvement.

## Phase 9b — Making the models better (after the research report)

Research report: `reports/Improving annotation AI models.md` (outside the repo).
Every change below was re-measured with the Phase 9 scripts; numbers are in
`eval/results/SUMMARY.md`.

### SAM: stable multi-click refinement (`services/sam_refine.py`)
Diagnosis: SAM was trained with the previous round's mask logits as an extra
prompt and with at most ~9 clicks; the app re-sent every click with no mask
memory. Changes, all class-agnostic and ~free on CPU:
1. **Mask feedback:** the decoder is called directly (Ultralytics' `masks=`
   path rescales the mask like an image) and gets the previous 256×256 logits
   as `mask_input`. Logits are cached per (image, exact prompt list), so a new
   click finds "same prompts minus this click" and undo just works.
2. **Click cap:** with mask memory only the last 8 clicks are sent.
3. **Guard:** if the result contradicts any click or collapses (IoU < 0.5 with
   the previous mask), a plain decode with all clicks is tried and the result
   with fewer contradicted clicks wins.
4. **First click:** among candidates scoring within 0.05 of the best, the
   largest (whole object rather than a part).
5. **Cleanup:** parts touched only by negative clicks are removed; small holes
   (< 1 % of the mask) are filled unless a negative click is in them.

Result (SAM 2.1-tiny, same objects; before → after): NoC@85 COCO 5.63 → 4.40,
TACO 2.80 → 2.50, game 1.26 → 1.19; NoC@90 COCO 9.68 → 7.93, game 2.51 → 1.51;
objects never reaching 0.85 on COCO 16.1 % → 8.4 %; mIoU after 20 clicks on
COCO 0.845 → 0.889 (no more sag). Tiny is now on par with SAM 2.1-small
(NoC@85 4.27), so the faster tiny model **stays the default**. The old behaviour
is kept behind `SamService(refine=False)` for the evaluation (`:plain`).

### Auto-label
| Change | Evidence (mAP@0.5) | Decision |
|---|---|---|
| Slider default 0.30 → **0.05**, score floor 0.01 | user-visible recall at 0.30 was 2 % on TACO; mAP unaffected (eval already used 0.001) | done |
| **Synonyms per label** (extra prompts, mapped back, merged by per-label NMS) | TACO 0.046 → 0.091, game 0.069 → 0.337 (synonyms written once in `eval/prompts/`, before seeing results) | done; Labels tab field |
| **Group-box filter** (a box ≥ 50 % of the image containing ≥ 2 same-label boxes) | removes a known YOLO-World failure | done |
| YOLOE-26s as the text detector | COCO 0.544 vs 0.576, TACO 0.066 vs 0.046, needs a 250–570 MB text encoder | **not** adopted |
| **"Find more like this"** (YOLOE-26s visual prompts from the project's own boxes) | test half: game 0.091 → **0.680**, but COCO 0.648 → 0.290, TACO 0.118 → 0.065 | separate button (E): best for things that are hard to name |
| **Small-object tiles** (full image + 2×2 tiles at 640 px) | TACO 0.046 → 0.060, COCO 0.576 → 0.562, ~5× time | optional checkbox |
| **Learned per-label thresholds** (F1-optimal from accept/reject history, ≥ 20 decisions) | no offline benchmark (needs real usage); unit-tested | optional checkbox |
| **Project model** (YOLO11n fine-tuned on the project's done images, background process) | test half: game 0.091 → **0.873**, COCO 0.648 → 0.667 (unfair: COCO-pretrained), TACO 0.118 → 0.022 (28 classes × ~6 examples is too little) | button in Settings; needs ≥ 8 done images |

Main lesson for the report: for an unfamiliar domain the biggest lever is the
user's own data (examples or a small trained model), not a bigger pretrained
model; but it needs enough examples per class. Text prompts stay best for
everyday classes, and synonyms are the cheapest improvement for unusual names.

**Design notes.** YOLOE for examples is loaded only on first use and only its
visual-prompt encoder is used (no text encoder download). Training runs in a
separate process (`python -m app.services.project_model`) so it can never block
or crash the API; progress is a `status.json` written atomically; a training
process that died is detected (`/proc/<pid>/stat`). Deleting a project deletes
its model. Feedback for thresholds is a new table (`suggestion_feedback`,
migration 0006) next to `labels.synonyms`.


## Phase 9c — Combined detector, automatic retraining, box → outline

### Combined auto-label: each label from the detector that suits it
Phase 9b showed the two detectors fail in opposite places: the project model is
excellent for classes it saw many times (game glitches 0.873) and useless for
classes with a handful of examples (TACO 0.022), while the label names are the
reverse. The new `combined` mode (the editor's *Project model* button) sends a
label to the project model only if it was trained on it with at least
`CLASS_MIN_BOXES` boxes (counts are stored with the model in `status.json`);
every other label, including labels added after training, goes to YOLO-World
with its name and synonyms. YOLO-World then only searches those labels.

Rule chosen with `eval/combined_eval.py` (same split as Phase 9b's test half;
both detectors run once, every rule scored on the same predictions; mAP@0.5):

| rule | TACO | game | COCO |
|---|---|---|---|
| label names only | **0.118** | 0.091 | 0.648 |
| project model only | 0.022 | **0.873** | 0.667 |
| switch ≥ 3 boxes | 0.101 | **0.873** | 0.656 |
| **switch ≥ 5 boxes (app)** | 0.099 | **0.873** | 0.653 |
| switch ≥ 10 boxes | 0.098 | **0.873** | 0.643 |
| switch ≥ 20 boxes | 0.106 | 0.629 | 0.647 |
| union ≥ 1 (both detectors for rare classes) | 0.022 | 0.873 | 0.679 |

- 3, 5 and 10 are within 0.01 of each other everywhere; 5 is the safer floor.
  Above ~20 the game classes (9–20 boxes each) fall back to names and lose.
- "Union" (both detectors' boxes for rare classes) is worse on TACO: the
  project model's many wrong low-score boxes for rare classes outrank correct
  ones. Not adopted.
- Honest limit: on TACO, label names alone are still best (0.118 vs 0.099),
  because even TACO's commonest classes had only ~10–20 training boxes. But
  combined fixes the failure of the project model (0.022 → 0.099), so the
  button is never a trap; the plain `project` mode stays in the API for the
  evaluation. COCO is not a fair test for the project model (COCO-pretrained).

### Automatic retraining
`projects.auto_retrain` (migration 0007, off by default, Settings checkbox).
When an image becomes *done* and the setting is on, training starts by itself
at 8 done images, then at every 10 more (counted from the last run's images,
also after a failed run, so a broken run is not retried on every click). It
runs only in assisted projects, never twice at once, and can never make
"mark done" fail. Because it now runs while the user works, the training
process uses `nice 10` and half the CPU threads (Ultralytics resets the thread
count when training starts, so its own `NUM_THREADS` is set).

### Box → outline
Any box (drawn, or an accepted suggestion) can become an exact polygon: SAM is
prompted with the box. The outline replaces the box only if its tight box
matches the original with IoU ≥ 0.6, otherwise SAM probably outlined a part
or a neighbour, and the box is kept with a message. Same guard for
"accept as mask" (Shift+Enter). All replacements of one action are one undo
step; a user box outlined by SAM becomes source `sam` (accepted unchanged), an
AI box keeps its source and status. The evaluation measures SAM 2.1-t's
outline from a ground-truth box at IoU 0.83 (COCO), 0.90 (TACO) and 0.95
(game), so turning boxes into polygons costs one click.

### Verified
190 backend/eval tests (new: counts and rule, combined endpoint, auto-retrain
targets/no double start/never fails/manual mode), 49 frontend tests
(`outlineFromBox`). In the running app: combined on a real image (person from
the project model, bus with 3 boxes and an untrained label by name, ~0.5 s);
"Outline 2 boxes" on the Street image, one Ctrl+Z restored both; the
auto-retrain checkbox. Test data removed afterwards.

## Phase 9d — Copy-paste augmentation for the project model

**Idea.** Large synthetic-data pipelines (simulated worlds) are far beyond a
course project, but their small cousin is cheap: *copy-paste* augmentation
(Ghiasi et al., CVPR 2021, arXiv:2012.07177) cuts objects out of the training
images and pastes them elsewhere, so a few dozen finished images show each object
in more places. Ultralytics has it built in (`copy_paste`, mode `flip`: mirrored
copies of the image's own objects, only where they do not cover other objects);
no new dependency.

**Catch found while building it.** Copy-paste needs polygon labels, and
Ultralytics silently drops *all* polygons of a dataset that mixes polygons and
plain boxes. So when copy-paste is on, every object is written as a polygon
(`project_model.label_lines`); a box becomes its rectangle. Checked on 10 TACO
images: 50 objects in the labels became 66 after augmentation.

**Measurement** (`eval/copypaste_eval.py`, same split, seed and epochs as the
project-model rows above; mAP@0.5 on the test half, one training run each):

| variant | TACO | games | COCO* |
|---|---|---|---|
| no copy-paste (before) | 0.022 | 0.873 | 0.667 |
| copy-paste, exact outlines | 0.016 | – | 0.674 |
| **copy-paste, boxes as rectangles (app)** | **0.023** | **0.915** | **0.680** |

(– : the game dataset has no outlines. *COCO is not a fair test of YOLO11n,
which starts from COCO weights.) The baseline row reproduced the earlier runs
exactly (deterministic training), so the differences come from copy-paste.

**Decision.** `COPY_PASTE = 0.5`, pasting rectangles for every annotation. The
clear gain is on the game screenshots (+0.04); COCO moves within noise (+0.01);
TACO stays near zero either way (there are too few examples per litter class;
the combined mode of Phase 9c already sends those labels to the text detector).
Pasting the exact outline was never better than the rectangle, perhaps because
the detector learns boxes and a rectangle keeps a little background context. So
users who draw only boxes get the same benefit as users who draw polygons, and
the app does not need the outlines. Training time did not change noticeably.

**Limits.** One seed per variant; differences of about 0.01 are within run-to-run
noise. Only the `flip` mode at a paste fraction of 0.5 was tested (no tuning).

**Verified.** 193 backend/eval tests (new: label lines as boxes / rectangles /
outlines, every object pasted as its box in a real training request, COCO
outline helper).


## Phase 9e — Smart tools: label this one next, mistake finder, label suggestion, search, near-duplicates

**One model for four of them, no new dependency.** CLIP ViT-B/32 (Radford et
al., 2021) is already in the Docker image as YOLO-World's text encoder; its
image half embeds an image or a crop in ~23 ms on the CPU. It knows "a photo
of X" for any kind of image, so the tools stay general-purpose. Image
embeddings are cached per project on disk (2 KB each).

### Label suggestion (`services/label_suggest.py`)
The crop under a box is compared with the label names (zero-shot) and with up
to 10 of the project's own boxes per label (training-free few-shot,
Tip-Adapter, Zhang et al. 2022). Measured on the test half with 10 examples per
class from the other half (`eval/clip_eval.py`, top-1 accuracy):

| | COCO | TACO | games |
|---|---|---|---|
| names only | 0.507 | 0.223 | 0.380 |
| names + examples (alpha 10) | 0.518 | 0.277 | 0.489 |
| examples only | 0.141 | 0.085 | 0.783 |
| **chosen per project (app)** | 0.518 | 0.223 | **0.783** |

No fixed weight suits every domain: names are right for everyday objects,
examples for things names describe badly (glitch types). So the app chooses the
weight **per project** by leave-one-out on its own boxes (each example
predicted from the others with every candidate weight). It picked alpha 10 on
COCO, names on TACO, examples only on games: the best or within 0.06 of
it (TACO: 0.223 vs 0.277 at alpha 10). Top-3 accuracy is 0.70 / 0.49 / 0.99, so
the right label is usually among the three chips shown.

### Text search
"a photo of <class>." over all images: precision@10 0.25 on COCO and 0.27 on
TACO vs 0.06 / 0.13 for a random order (about 2–4x better); mean AP 0.48 /
0.32. Useful for finding images, not for exact filtering. On game screenshots
glitch names mean little to CLIP (0.53 vs 0.46 random).

### Near-duplicates
Exact copies are refused at upload (hash). For edited copies CLIP similarity
was measured on a hard case (half size, JPEG quality 40, 5 % crop, brighter):
median 0.89–0.90, while different photos (COCO, TACO) reach at most 0.87–0.91,
and different screenshots of one game up to 0.95. Default **0.92**: no false
pairs on COCO/TACO, 6 among ~4,600 game pairs, 18–25 % of these hard copies
found (lighter edits score higher). *strict* (0.96) / *loose* (0.88) settings
let the user trade between them.

### Label this one next (`services/next_image.py`)
Score = diversity (how unlike the image is to every finished image, CLIP) +
uncertainty (how many half-sure detections the project model makes; Settles
2009, Sener & Savarese 2018). Simulated with `eval/active_eval.py`: a user labels
the training half in the suggested order or in random order, the project model
is retrained every 8 images and scored on the test half (mAP@0.5, mean of 2
starting seeds, same first 8 images for both orders):

| images labelled | 8 | 16 | 24 | 32 |
|---|---|---|---|---|
| games, random | 0.584 | 0.637 | 0.769 | **0.889** |
| games, smart | 0.584 | **0.745** | 0.775 | 0.801 |
| COCO, random | 0.632 | 0.628 | 0.671 | 0.674 |
| COCO, smart | 0.632 | **0.678** | 0.669 | 0.679 |

Honest reading: the smart order helps **early** (16 images: +0.11 on games,
+0.05 on COCO, in both seeds), is even at 24, and on games random order is
**better at 32** (0.89 vs 0.80, both seeds). A likely cause is a known weakness
of diversity sampling: once the common cases are covered it keeps choosing
unusual images, while the test set is mostly typical ones.

**Fix tried: mix in random picks.** From 24 finished images on, every second
suggestion is a random unfinished image (`next_image.MIX_AFTER`; the reason
shown says so). Re-run on games (same seeds; identical to smart up to 24):

| games, 32 images | seed 0 | seed 1 | mean |
|---|---|---|---|
| random order | 0.892 | 0.887 | **0.889** |
| smart only | 0.793 | 0.809 | 0.801 |
| app (smart, then mixed) | 0.857 | 0.804 | 0.830 |

Mixing recovers about a third of the gap (+0.03) but random order is still
better at 32 on games; on COCO all orders were even at 24–32. With 2 seeds and
a ~44-image test half the differences are within the noise between seeds
(up to 0.1), so the conclusion is modest: the button gets a useful model
sooner (clear gain at 16 images), and later it is about as good as random.
Kept mixed rather than switching to pure random after 24, because one dataset
and two seeds are too little evidence to tune the switch point. Plot:
`eval/results/active_learning.png`.

### Mistake finder (`services/label_check.py`)
The project model is compared with the user's finished annotations: a
confident detection with no annotation ("possibly missed"), an overlapping one
with another label ("label may be wrong"), or a same-label box with IoU
0.2–0.6 ("box may not fit"); idea of confident learning (Northcutt et al.,
2021). Measured with `eval/label_check_eval.py`: 10 % of objects broken (a third
each deleted, relabelled, shifted), the model trained on the broken training
half as a user's would be. App default: confidence >= 0.5.

| at confidence 0.5 | games | COCO | TACO |
|---|---|---|---|
| images not trained on: mistakes found | **8 / 9** | 10 / 37 | 0 / 17 |
| ... share of issues that are real mistakes | 0.62 | 0.20 | 0 |
| images trained on: mistakes found | 4 / 10 | 14 / 38 | 1 / 27 |

It works when the project model is good (games, mAP 0.79: nearly every
mistake found, most issues real); on COCO it finds about a third, with many
issues that are not injected mistakes (some are real gaps in COCO's own
labels, e.g. unlabelled background people); on TACO the project model is too
weak to judge anything. On images the model was trained on it finds fewer,
because it partly learns the mistakes; the UI says so. So the button is
shown only in assisted mode with a trained model and labels with >= 5
training boxes, and the text tells the user it is a second opinion.

## Phase 9f — Hidden "background names" for auto-label

**Problem (found by testing the app):** an open-vocabulary detector must choose among the names it is given. In a
project with the labels *person, bus, shoe, window*, the cars in a street photo were suggested as **bus**: the model
had no better word.

**Fix (`services/detector.py`, `BACKGROUND_NAMES`):** about 50 common object names (our own generic list: car,
truck, bicycle, chair, …) are added as hidden extra prompts. Names that share a word with a project label or synonym
are left out, so they never compete with a real label. A label box that a hidden-name box overlaps (IoU ≥ 0.5)
**with a higher score** is dropped. Hidden boxes are never returned. The per-image detection budget is tripled so
the hidden boxes don't crowd out real ones.

**Evaluation (`eval/distractor_eval.py` → `eval/results/background_names.csv`, YOLO-World v2-s, 100 images each):**

| Setting | mAP@0.5 without → with | precision at 0.30 without → with | recall at 0.30 |
|---|---|---|---|
| COCO, only 4 of 80 classes as labels (6 random groups) | 0.585 → **0.621** | 0.42 → **0.56** | 0.546 → 0.546 |
| TACO, all 28 litter classes | 0.046 → 0.039 | 0.29 → 0.27 | 0.022 → 0.022 |
| Game glitches, all 4 classes | 0.076 → **0.011** | 0 → 0 | 0 → 0 |

The COCO case is favourable: the hidden list shares many words with COCO's classes. On unusual vocabularies the
hidden names *hurt*: game screenshots contain people and cars, whose hidden boxes swallow the glitch boxes.

**Decision:** on by default only when **at least half of the labels are everyday object names** (`everyday_labels`).
Under this rule it is on for the example project (4/4), off for TACO (bottle, cup and shoe: 3/28) and off for the game
glitches (0/4). The user can override it with the *Ignore other objects* checkbox in the auto-label panel.

**Limitation (seen on a small night photo):** a tiny car's hidden "car" box and the wrong "bus" box often have
different shapes, overlap less than 0.5, and the "bus" box stays. The real fix for a user is to add the missing
label. With a `car` label, the detector found those cars at up to 0.37 confidence. The IoU threshold was not
tuned (no time before the deadline).
