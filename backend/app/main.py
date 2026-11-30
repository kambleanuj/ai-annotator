"""FastAPI application entry point.

Run with: uvicorn app.main:app --host 0.0.0.0 --port 8000
All routes live under the `/api` prefix so the frontend can proxy one path.
"""

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.api import ai, annotations, assist, export, health, images, labels, project_model, projects, sessions
from app.config import get_settings
from app.services.detector import get_detector_service
from app.services.sam import get_sam_service

settings = get_settings()
logging.basicConfig(level=settings.log_level.upper())
logger = logging.getLogger("annotator")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Startup/shutdown hook. Later phases load AI models here, once."""
    settings.media_dir.mkdir(parents=True, exist_ok=True)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    # Export zips are temp files deleted after download; remove leftovers from a crash.
    for leftover in (settings.data_dir / "tmp").glob("*.zip"):
        leftover.unlink(missing_ok=True)
    if settings.ai_load_on_startup:
        # Load models once, in the background: the API is usable immediately and
        # /api/ai/status reports "loading" until the model is ready.
        threading.Thread(target=get_sam_service().load, name="load-sam", daemon=True).start()
        threading.Thread(target=get_detector_service().load, name="load-detector", daemon=True).start()
    logger.info("Backend started (version %s), data dir: %s", __version__, settings.data_dir)
    yield


app = FastAPI(
    title="AI-Assisted Image Annotation API",
    version=__version__,
    lifespan=lifespan,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

for router in (
    health.router, projects.router, labels.router, images.router, annotations.router, export.router, ai.router,
    project_model.router, assist.router,
    sessions.router,
):
    app.include_router(router, prefix="/api")
