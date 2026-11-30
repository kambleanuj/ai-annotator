# AI Annotator: AI-assisted image annotation platform

A general-purpose web tool for labelling images with **bounding boxes and polygons**, where AI models help
**while you annotate**: click an object to outline it, let the AI suggest boxes for your labels, and review the
suggestions. It works for any kind of image (photos, litter, game screenshots…), and the AI only ever looks for
**your project's own label names**.

Course project for *AI Vision* (Prof. Dr.-Ing. Binh Vu), SRH University Heidelberg, 2026.
Built from scratch: no code or UI from existing annotation tools is used. All models and datasets are cited in
[docs/REFERENCES.md](docs/REFERENCES.md).

Author: Anuj Milind Kamble (100006864)

Exported annotated dataset: [dataset-coco.zip](dataset-coco.zip) (8 images, 14 annotations, COCO format, made with this tool)

## Features

**Annotating**
- Projects, per-project labels (add them from the editor too), image upload (multi-file, drag-and-drop, zip).
- Editor: boxes and polygons, move/resize, undo/redo, autosave, zoom/pan, keyboard shortcuts (press `?`).
- Export to COCO, YOLO (detection and segmentation) and Pascal VOC.

**AI help** (switch between *AI on* and *Manual* from the editor's top bar)
- **Smart tool (S):** click an object and SAM 2.1 outlines it; more clicks refine it.
- **Auto-label (A):** YOLO-World v2 finds your labels by name and shows them as dashed suggestions to accept or
  reject. Options: small-object search (tiles), "like my drawn examples" (YOLOE visual prompts), hidden
  common-object names, learned per-label thresholds.
- **Project model:** a small detector trained on your own finished images (in the background, on CPU),
  combined with the label names.
- **Smart tools:** label suggestion for a drawn box, "Label this one next" (active learning), text search
  (CLIP), near-duplicate finder, mistake finder.

**Measuring the effort saved**
- Interaction log (active time, clicks, keys, AI accepted/modified/rejected) per session and mode, CSV export,
  and an analysis script comparing manual and assisted annotation.

## Results (CPU only, 3 domains)

| | Everyday photos (COCO) | Litter (TACO) | Game glitches |
|---|---|---|---|
| Smart tool: outline quality after 1 / 5 clicks (mIoU) | 0.67 / 0.87 | 0.82 / 0.90 | 0.90 / 0.94 |
| Smart tool: clicks saved vs drawing a polygon (IoU ≥ 0.85) | 52 % | 68 % | 70 % |
| Auto-label by name, all 100 images (mAP@0.5) | 0.58 | 0.05 | 0.07 |
| Auto-label by name, test half (mAP@0.5) | 0.65 | 0.12 | 0.09 |
| Project model trained on the other half, same test half (mAP@0.5) | 0.67 | 0.02 | 0.87 |

Auto-label by name works well for everyday objects; for unusual classes the project model learns them from
your own work. Full tables, plots and failure examples: [eval/results/SUMMARY.md](eval/results/SUMMARY.md).
Design decisions with their evidence: [docs/DECISIONS.md](docs/DECISIONS.md).

## Documentation

| File | Contents |
|---|---|
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | How to use the app |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, data model, API |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Why each model and method was chosen, with measurements |
| [docs/DESIGN.md](docs/DESIGN.md) | The "darkroom / light table" UI design |
| [docs/REFERENCES.md](docs/REFERENCES.md) | Models, datasets, papers and licences |
| [eval/DATASETS.md](eval/DATASETS.md) | Evaluation datasets and how they are downloaded |
| [eval/USER_STUDY.md](eval/USER_STUDY.md) | How to run the user test |

## Quick start

Requirements: [Docker Desktop](https://www.docker.com/products/docker-desktop/)
(or OrbStack/Colima) with Compose v2. Give Docker at least 6–8 GB RAM.

```bash
docker compose up --build
```

| What | URL |
|---|---|
| Web app | http://localhost:3000 |
| API docs (Swagger) | http://localhost:3000/api/docs |
| Health check | http://localhost:3000/api/health |

Four containers start: `db` (PostgreSQL), `backend` (FastAPI), `frontend`
(Next.js) and `gateway` (nginx). Only the gateway is published to your
machine; it sends `/api/*` to the backend and everything else to the frontend.

**First build** downloads PyTorch (CPU), Ultralytics, and the model weights
(SAM 2.1-tiny, YOLO-World v2-s, CLIP ViT-B/32), giving a ~3 GB image; this
takes a few minutes. After that the app works offline.
The AI model loads in the background in a few seconds after start; the editor
shows "AI: ready" when it can be used.

**GPU (NVIDIA, optional):** build with a CUDA PyTorch wheel index, e.g.
`docker compose build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 backend`,
and give the backend service GPU access; `AI_DEVICE=auto` picks the GPU.

The database schema is created/updated automatically on backend start
(`alembic upgrade head`). Data lives in Docker volumes (`pgdata`, `media`,
`models`) and survives restarts. `docker compose down -v` deletes it.

## Configuration

Nothing is required. To change ports or credentials, copy `.env.example` to
`.env` and edit it.

## Running tests

```bash
docker compose run --rm backend pytest
```

This includes tests that run the real SAM model on synthetic shapes.

## Evaluation

One command downloads the three evaluation datasets (COCO, TACO, game
screenshots with synthetic glitches; see [eval/DATASETS.md](eval/DATASETS.md)),
measures SAM (mIoU after 1/3/5 clicks, NoC@85/90, box prompt) and auto-label
(mAP@0.5, mAP@0.5:0.95, per class), saves failure examples and writes
[eval/results/SUMMARY.md](eval/results/SUMMARY.md):

```bash
docker compose run --rm backend python -m eval.run_all
```

About 4–5 hours on a laptop CPU (three SAM models, three detectors, project models with and without copy-paste, smart-tool simulations); add
`--quick` for a 5-minute check with the default models on 15 images per
dataset. Individual steps: `python -m eval.download_data`, `eval.sam_eval`,
`eval.detector_eval`, `eval.summary`. Unit tests of the evaluation code:
`docker compose run --rm backend python -m pytest eval/tests`.

**User test (effort saved):** follow [eval/USER_STUDY.md](eval/USER_STUDY.md)
(`python -m eval.user_study` prepares two balanced image sets), then

```bash
docker compose run --rm backend python -m eval.effort_analysis --project 5 --project 6
```

compares manual and assisted mode (time and clicks per object, annotation
quality vs ground truth, Mann–Whitney U test, plots).

Model speed benchmarks (used to choose the default models):

```bash
docker compose run --rm backend python -m eval.benchmark_sam_speed
```

Measures SAM model speed on your machine (`eval/results/sam_speed.csv`).

```bash
docker compose run --rm backend python -m eval.benchmark_detector_speed
```

Compares the open-vocabulary detectors (`eval/results/detector_speed.csv`).

Tests use a separate `<db>_test` database, so they never touch your data.

Frontend checks:

```bash
cd frontend && npm ci && npm test && npm run typecheck && npm run lint && npm run build
```

`npm test` runs the Vitest unit tests for the coordinate utilities and
undo/redo history.

**Not in this repository** (too large or regenerated): the evaluation images (`eval/data/`, made by
`python -m eval.download_data`), the user-study sets (`eval/user_study/`, made by `python -m eval.user_study`)
and the model weights (downloaded during `docker compose up --build`).

## Repository layout

```
frontend/   Next.js (TypeScript, App Router) + Tailwind
gateway/    nginx config: single entry point, routes /api to the backend
backend/    FastAPI app: app/api (routes), app/models (ORM), app/db, app/services, migrations/, tests/
eval/       evaluation scripts, DATASETS.md, results/
docs/       ARCHITECTURE.md, DECISIONS.md, DESIGN.md, REFERENCES.md, USER_GUIDE.md
```

## Troubleshooting

- **`port is already allocated`** — another program uses port 3000. Set
  `APP_PORT` in `.env` (e.g. `APP_PORT=3001`) and open that port instead.
- **"The backend server is not responding"** — the backend is starting or
  crashed; check `docker compose logs backend`.
- **Frontend development without Docker** — run the backend on port 8000, then
  `cd frontend && npm run dev`; `/api` is forwarded to `BACKEND_URL`
  (default `http://localhost:8000`).
- **Start from scratch** — `docker compose down -v && docker compose up --build`.
