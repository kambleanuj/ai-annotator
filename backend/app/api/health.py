"""Health check endpoint.

Used by Docker Compose (container healthcheck), by the frontend status page,
and by humans debugging a deployment. It reports whether the database is
reachable and which migration revision the database is at.
"""

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import __version__
from app.db.session import get_db

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str  # "ok" or "degraded"
    version: str
    database: str  # "ok" or "error"
    migration: str | None  # current Alembic revision, None if unknown


@router.get("/health", response_model=HealthResponse)
def health(response: Response, db: Session = Depends(get_db)) -> HealthResponse:
    """Return 200 when the API and database work, 503 otherwise."""
    try:
        db.execute(text("SELECT 1"))
        revision = db.execute(text("SELECT version_num FROM alembic_version")).scalar()
        db_status = "ok"
    except SQLAlchemyError:
        revision = None
        db_status = "error"

    if db_status != "ok":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        version=__version__,
        database=db_status,
        migration=revision,
    )
