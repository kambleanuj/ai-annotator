# Architecture

## Components

```mermaid
flowchart LR
    B[Browser] -->|"http://localhost:3000"| G["gateway<br/>nginx"]
    G -->|"/*"| F["frontend<br/>Next.js server"]
    G -->|"/api/* (streamed)"| A["backend<br/>FastAPI"]
    A -->|SQLAlchemy| D[("db<br/>PostgreSQL")]
    A --- V1[["volume: media<br/>images, thumbnails"]]
    A --- V2[["volume: models<br/>model weights"]]
    D --- V3[["volume: pgdata"]]
```

- **gateway** (nginx) is the only service published to the host. It routes
  `/api/*` to the backend and everything else to the frontend, so the browser
  sees one origin (no CORS). Uploads are streamed, not buffered.
- **frontend** serves the UI (Next.js production server).
- **backend** owns all business logic, file storage and (later) AI inference.
- **db** stores projects, labels, image metadata, annotations and interaction logs.

Startup order is enforced by health checks: `db` → `backend` (runs
`alembic upgrade head`, then serves) → `frontend` → `gateway`.

## Upload data flow

1. Browser sends each file (`multipart/form-data`) to `POST /api/projects/{id}/images`.
2. nginx streams it to FastAPI (no buffering); FastAPI spools it to a temp file on disk.
3. `services/uploads.py`: zip? → iterate entries. For each image: SHA-256 → duplicate check.
4. `services/image_processing.py`: decode with Pillow (validates), apply EXIF
   rotation, convert to 8-bit if needed, make 256 px thumbnail.
5. `services/storage.py`: write original (+ working copy if needed) + thumbnail
   under `media/project_<id>/`, then insert the `images` row.
6. Response: one result per file (`created` / `duplicate` / `error` + message).

## Coordinate convention

All annotation coordinates are **pixels of the working image**: origin
top-left, x right, y down, size = `images.width × images.height`, floats
rounded to 0.01 px. The working image is the upload with EXIF rotation applied
and converted to 8-bit.

- Box: `x, y, w, h` (COCO-style top-left + size).
- Polygon: `points = [[x, y], ...]` (≥ 3, implicitly closed); `x, y, w, h` is
  its bounding box, computed by the server.
- Conversions screen ↔ image happen only in `frontend/lib/geometry.ts`;
  export conversions (COCO / YOLO / VOC) only in `backend/app/services/export_formats.py`.

## SAM click data flow

```mermaid
sequenceDiagram
    participant U as User
    participant E as Editor (browser)
    participant B as Backend (FastAPI)
    participant S as SamService
    E->>B: POST /images/{id}/sam/prepare (on open, and for the next image)
    B->>S: encode image once (≈0.7 s CPU) → LRU cache
    U->>E: click / Alt-click / drag box (Smart tool)
    E->>B: POST /images/{id}/sam/predict {points, labels, box} (image px)
    B->>S: cached embedding + prompt decoder (≈50 ms)
    S-->>B: mask → polygon (mask_utils) + box + score
    B-->>E: preview (dashed)
    U->>E: press 1–9 (label) or Enter
    E->>E: add polygon/box, source=sam, ai_status=accepted_unchanged
    E->>B: autosave PUT /annotations
```

- Model loaded once at startup in a background thread; one lock serialises
  predictor use; endpoints run in FastAPI's thread pool (non-blocking).
- Multi-click refinement (`services/sam_refine.py`): the decoder is called
  directly (not through Ultralytics' predictor) so the previous click's
  256×256 low-res logits can be fed back as `mask_input`, cached per
  (image, exact prompt list), so undo just works. With that memory only the last 8
  clicks are sent; a result that contradicts any click or collapses (IoU < 0.5
  with the previous mask) falls back to a plain decode; the first click prefers
  the larger of near-tied candidates; the final mask is cleaned (parts with only
  negative clicks removed, small holes filled).
- Settings (env): `SAM_MODEL` (default `sam2.1_t.pt`), `AI_DEVICE` (`auto`),
  `TORCH_THREADS` (0 = all cores), `SAM_CACHE_SIZE` (12).

## Auto-label data flow

1. User presses **A**. Editor → `POST /api/images/{id}/autolabel`.
2. Backend loads the project's labels (user order) and calls
   `DetectorService.detect(image, [label names])`.
3. If the label names changed since the last call, they are encoded as text
   prompts (CLIP for YOLO-World; kept in memory). Otherwise reused.
4. Detector runs (≈200 ms CPU at 640 px) → boxes (+ polygons for YOLOE) with
   class indices → mapped back to label ids.
5. Editor shows suggestions above the slider threshold that don't duplicate an
   existing annotation; the user accepts (as box, or as SAM-refined polygon)
   or rejects. Accepted ones become annotations (`source=auto`) and autosave.

Settings: `DETECTOR_MODEL` (default `yolov8s-worldv2.pt`), `DETECTOR_IMGSZ` (640).

Auto-label options (request body `{mode, tiles}`):

| Mode | Model | Prompts |
|---|---|---|
| `text` (default) | YOLO-World v2-s | label names + their synonyms; synonym hits map back to the label, duplicates merged (per-label NMS), "group boxes" around several same-label objects dropped |
| `examples` | YOLOE-26s (`EXAMPLES_MODEL`, loaded on first use, visual encoder only) | up to 5 boxes per label from other images of the project; one visual embedding per reference image, averaged per label |
| `project` | YOLO11n fine-tuned on the project's done images | the trained class names, matched to labels by name |
| `combined` | both: YOLO11n for labels it was trained on with ≥ `CLASS_MIN_BOXES` (5) boxes, YOLO-World for the rest | per-class box counts are stored with the model (`status.json` → `counts`); `label_sources` in the answer says which detector served each label |

`tiles: true` also runs on a 2×2 grid of overlapping tiles (60 % of each side),
each resized to 640 px, merged with the full-image pass. Every accept/reject in
the editor is stored (`suggestion_feedback`); `GET /projects/{id}/autolabel/thresholds`
returns the F1-optimal threshold per label (≥ 20 decisions, ≥ 3 of each).

**Project model training:** `POST /projects/{id}/model/train` writes the done
images as a YOLO dataset under `/data/models/projects/<id>/` (80/20 split) and
starts `python -m app.services.project_model` as a separate process (training
never blocks the API); progress and validation mAP go to `status.json`. The
child runs at low priority (`nice 10`) on half the CPU threads, so the editor
stays responsive while it trains. Training uses copy-paste augmentation
(`COPY_PASTE` = 0.5): each object's box is pasted as a mirrored rectangle, so
the label files are written as polygons (Ultralytics needs that for copy-paste).

**Automatic retraining** (`projects.auto_retrain`, migration 0007): when an
image becomes *done*, `PATCH /images/{id}` calls `maybe_retrain`, which starts
the same training if the setting is on, the project is in assisted mode, no run
is active, and the number of done images has reached the next target
(`MIN_IMAGES` = 8 for the first model, then the last run's images +
`RETRAIN_EVERY` = 10, also after a failed run so it is not retried on every
click). It never makes the PATCH fail.

**Box → outline** is done in the browser: each box is sent to
`/sam/predict` as a box prompt; the outline replaces the box only if its tight
box matches the original with IoU ≥ 0.6 (`outlineFromBox` in
`lib/quality.ts`), otherwise the box is kept. All replacements are one undo step.

## Smart tools (`api/assist.py`)

| Feature | Endpoint | How |
|---|---|---|
| Text search | `GET /projects/{id}/search?q=` | CLIP ViT-B/32 image embeddings (`services/clip_embed.py`) vs the text embedding, cosine, best first |
| Near-duplicates | `GET /projects/{id}/duplicates?threshold=` | pairs with cosine ≥ 0.92 (default) |
| Label suggestion | `POST /images/{id}/suggest-label` | crop embedding vs label names (+ synonyms) and up to 10 recent boxes per label from other images (Tip-Adapter-style affinity); the weight between the two is chosen per project by leave-one-out on its own boxes (`services/label_suggest.py`) |
| Label this one next | `GET /projects/{id}/next-image?current=` | `services/next_image.py`: diversity (1 − similarity to the nearest finished image) + project-model uncertainty (Σ 1 − \|2s − 1\| over its detections), each normalised |
| Mistake finder | `GET /projects/{id}/check-labels`, `GET /images/{id}/issues` | `services/label_check.py`: project-model detections vs saved boxes → missed / wrong_label / loose_box, ranked by confidence; only labels with ≥ `CLASS_MIN_BOXES` training boxes; `in_training` from the image ids stored in `status.json` |

Image embeddings are cached as `.npy` files under
`/data/models/projects/<id>/clip/` (2 KB per image, keyed by image id and
file version, deleted with the project); crop embeddings and project-model
predictions are cached in memory (predictions until the model is retrained).
Next image, label suggestion and the mistake finder return 403 in manual mode.

## Export zip layouts

| Format | Contents |
|---|---|
| COCO | `annotations.json`, `images/`, `classes.txt`, `README.txt` |
| YOLO det / seg | `data.yaml`, `images/train/`, `labels/train/*.txt`, `classes.txt`, `README.txt` |
| Pascal VOC | `Annotations/*.xml`, `JPEGImages/`, `ImageSets/Main/default.txt`, `classes.txt`, `README.txt` |

## Editor save flow

1. Every edit produces a new annotation list in the editor (undo history).
2. 800 ms after the last edit, `useAutosave` sends
   `PUT /api/images/{id}/annotations {revision, annotations: [...]}`.
3. Backend locks the image row, checks `revision`, validates every shape
   (`services/geometry.py`), diffs against stored rows (insert / update /
   delete), updates image status, increments `annotation_revision`, commits.
4. Response: the stored list + new revision. A stale revision → 409 → editor
   stops autosaving and asks to reload.

Quality rules: `MIN_SIZE_PX = 4` lives in `backend/app/services/geometry.py`
(`check_min_size`, applied to new or reshaped annotations only) and is mirrored
in `frontend/lib/quality.ts` (`sizeProblem`) for instant feedback. The
duplicate check (`findDuplicates`, shape IoU > 0.5, same label) runs only in
the editor, after each creation; it warns, it never blocks.

## Interaction logging flow

```mermaid
sequenceDiagram
    participant E as Editor (useInteractionLog)
    participant API as FastAPI
    participant DB as Postgres
    Note over E: image opened → new session id (UUID),<br/>ActivityClock starts
    E->>E: pointer / key / wheel → touch clock, count clicks & keys
    E->>E: editor actions → count (box drawn, SAM accepted, suggestion rejected…)
    loop every 10 s if something changed, on tab hidden, on leaving the image
        E->>API: PUT /images/{id}/sessions/{sid} (running totals, mode)
        API->>DB: insert or update; each counter = max(old, new)
    end
    Note over API,DB: effort.csv joins sessions (summed per image)<br/>with final annotations (by source / ai_status)
```

## Database schema

| Table | Columns |
|---|---|
| `projects` | `id`, `name`, `description`, `annotation_mode` (CHECK in assisted / manual), `created_at`, `updated_at` |
| `labels` | `id`, `project_id` → `projects.id` (ON DELETE CASCADE), `name`, `color`, `position`, `synonyms` (JSON list), timestamps; unique (`project_id`, `name`) |
| `images` | `id`, `project_id` → `projects.id` (ON DELETE CASCADE), `original_filename`, `original_file`, `working_file` (NULL = original is used), `thumb_file`, `sha256` (unique per project), `file_size`, `width`, `height` (working image), `original_format`, `original_mode`, `exif_orientation`, `status` (CHECK in unlabeled / in_progress / done), timestamps |

| `annotations` | `id` (UUID, client-generated), `image_id` → `images.id` (ON DELETE CASCADE), `label_id` → `labels.id` (no cascade, DEFERRABLE INITIALLY DEFERRED), `type` (bbox / polygon), `x`, `y`, `w`, `h`, `points` (JSON, polygons only), `area`, `source` (manual / sam / auto), `ai_status` (NULL / accepted_unchanged / modified / rejected), `confidence`, `sort_order` (position in the editor list), timestamps |

| `work_sessions` | `id` (UUID, client-generated), `image_id` → `images.id` (ON DELETE CASCADE), `mode`, `active_ms`, `wall_ms`, `clicks`, `key_presses`, `manual_created`, `edits`, `deletions`, `undos`, `sam_prompts`, `sam_accepted`, `auto_runs`, `auto_suggested`, `auto_accepted`, `auto_rejected`, `annotations_at_end`, timestamps (= session start / last report) |

`images` also has `annotation_revision` (optimistic locking for saves).

| `suggestion_feedback` | `id`, `label_id` → `labels.id` (CASCADE), `image_id` → `images.id` (CASCADE), `score`, `accepted`, timestamps |

Migrations: `0001` projects + labels, `0002` images, `0003` annotations, `0004` annotation sort order, `0005` annotation mode + work sessions, `0006` label synonyms + suggestion feedback.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | API + DB status and migration revision (200 / 503) |
| GET | `/api/docs` | Interactive OpenAPI documentation |
| GET / POST | `/api/projects` | List (with progress counts) / create |
| GET / PATCH / DELETE | `/api/projects/{id}` | Read / rename, describe, set `annotation_mode` / delete (with files) |
| GET / POST | `/api/projects/{id}/labels` | List (ordered) / create (color auto-picked if omitted) |
| PATCH / DELETE | `/api/labels/{id}` | Rename, recolor, set synonyms / delete (409 if used, unless `?force=true`) |
| PUT | `/api/projects/{id}/labels/order` | Reorder (full list of ids) |
| GET | `/api/projects/{id}/labels/export?format=json\|txt` | Download label list |
| POST | `/api/projects/{id}/labels/import` | Merge labels from JSON/TXT file |
| POST | `/api/projects/{id}/images` | Upload images / zips (per-file report) |
| GET | `/api/projects/{id}/images?status=&offset=&limit=` | Paged list + counts per status |
| GET / PATCH / DELETE | `/api/images/{id}` | Metadata / set status / delete (with files) |
| GET | `/api/images/{id}/neighbors?status=` | Prev/next id and position within a filter |
| GET | `/api/images/{id}/file?variant=working\|original\|thumb&v=` | Image bytes (`v` = `file_version` → cached forever) |
| GET / PUT | `/api/images/{id}/annotations` | Load / save the full annotation list (with `revision`) |
| GET | `/api/ai/status` | Model name, device and load state (loading / ready / error) |
| POST | `/api/images/{id}/sam/prepare` | Encode the image now (cached); returns whether it was cached |
| POST | `/api/images/{id}/sam/predict` | `{points, labels, box}` → `{polygon, bbox, area, parts, score, inference_ms}` |
| POST | `/api/images/{id}/autolabel` | `{label_ids?, mode: text\|examples\|project\|combined, tiles}` → suggestions `{label_id, score, bbox, polygon?}` (score ≥ 0.01; nothing saved) |
| POST | `/api/images/{id}/autolabel/feedback` | `{items: [{label_id, score, accepted}]}`: record accept/reject decisions |
| GET | `/api/projects/{id}/autolabel/thresholds` | Learned threshold per label (or null) |
| GET | `/api/projects/{id}/model` | Project model status (training progress, validation mAP, done images, `auto_retrain`, `next_auto_at`) |
| POST | `/api/projects/{id}/model/train` | Train the project model on the done images (background process) |
| | | (the three AI endpoints above answer 403 when the project is in manual mode) |
| PUT | `/api/images/{id}/sessions/{session_id}` | Report an editing session's running totals (idempotent, max per counter) |
| GET | `/api/projects/{id}/sessions` | All sessions (JSON) |
| GET | `/api/projects/{id}/sessions.csv` | Raw interaction log, one row per session |
| GET | `/api/projects/{id}/effort.csv` | One row per image: summed effort + final annotations by source / AI outcome |
| GET | `/api/projects/{id}/effort/summary` | Per-mode totals and averages (shown in the Export tab) |
| GET | `/api/projects/{id}/export/summary?only_done=` | Counts of what an export would contain |
| GET | `/api/projects/{id}/export?format=coco\|yolo_det\|yolo_seg\|voc&only_done=&include_images=` | Download dataset zip |

