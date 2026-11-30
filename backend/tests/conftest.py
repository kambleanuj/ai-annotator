"""Shared test fixtures.

Tests run against a SEPARATE database so they never touch your real data:
- In Docker: `<DATABASE_URL>_test` on the same Postgres server (created on demand).
- Override with TEST_DATABASE_URL (e.g. `sqlite:///./test.db` for a quick local run).
"""

import os
import shutil
import tempfile
from collections.abc import Iterator

# Uploaded files written during tests go to a throw-away folder, never to the
# real /data volume. Must be set before the app (and its settings) is imported.
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="annotator-test-")
# Don't load real AI models in the background during tests (they use fakes or load explicitly).
os.environ["AI_LOAD_ON_STARTUP"] = "false"

import pytest  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, event, text  # noqa: E402
from sqlalchemy.engine import Engine, make_url  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db.session import get_db  # noqa: E402
from app.main import app  # noqa: E402

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _test_database_url() -> str:
    explicit = os.environ.get("TEST_DATABASE_URL")
    if explicit:
        return explicit
    url = make_url(get_settings().database_url)
    return url.set(database=f"{url.database}_test").render_as_string(hide_password=False)


def _ensure_postgres_database(url: str) -> None:
    """Create the test database on the Postgres server if it is missing."""
    parsed = make_url(url)
    if not parsed.drivername.startswith("postgresql"):
        return
    admin = create_engine(parsed.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": parsed.database}
        ).scalar()
        if not exists:
            conn.execute(text(f'CREATE DATABASE "{parsed.database}"'))
    admin.dispose()


def alembic_config(url: str) -> Config:
    """Alembic config pointing at the given database."""
    cfg = Config(os.path.join(BACKEND_DIR, "alembic.ini"))
    cfg.set_main_option("script_location", os.path.join(BACKEND_DIR, "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


@pytest.fixture(scope="session")
def database_url() -> str:
    url = _test_database_url()
    _ensure_postgres_database(url)
    return url


@pytest.fixture(scope="session")
def engine(database_url: str) -> Iterator[Engine]:
    """Fresh schema for the test session: downgrade to empty, then upgrade."""
    cfg = alembic_config(database_url)
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    eng = create_engine(database_url)
    if eng.dialect.name == "sqlite":
        # SQLite ignores ON DELETE CASCADE unless this is switched on per connection.
        event.listen(eng, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys=ON"))
    yield eng
    eng.dispose()


@pytest.fixture(autouse=True)
def _clean_tables(request: pytest.FixtureRequest) -> Iterator[None]:
    """Empty all data tables and uploaded files after each test that used the database."""
    yield
    shutil.rmtree(get_settings().media_dir, ignore_errors=True)
    if "engine" not in request.fixturenames:
        return
    eng: Engine = request.getfixturevalue("engine")
    with eng.begin() as conn:
        # Deleting projects cascades to labels and images.
        conn.execute(text("DELETE FROM projects"))


@pytest.fixture()
def db_session(engine: Engine) -> Iterator[Session]:
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


@pytest.fixture()
def client(engine: Engine) -> Iterator[TestClient]:
    """HTTP client whose requests use the test database."""
    TestSession = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    def override_get_db() -> Iterator[Session]:
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
