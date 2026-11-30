"""Engine and per-request session.

We use synchronous SQLAlchemy. FastAPI runs plain `def` endpoints in a thread
pool, so DB calls do not block the event loop, and the code stays simpler than
the async variant (see docs/DECISIONS.md).
"""

from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings

engine = create_engine(get_settings().database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency: open a session for one request, always close it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
