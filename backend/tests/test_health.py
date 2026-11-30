"""Health endpoint behaviour."""

from collections.abc import Iterator

from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.db.session import get_db
from app.main import app
from tests.conftest import alembic_config


def test_health_ok(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    head = ScriptDirectory.from_config(alembic_config("unused")).get_current_head()
    assert body["migration"] == head


def test_health_reports_db_failure() -> None:
    """If the database is unreachable the endpoint returns 503, not a crash."""
    broken = create_engine("postgresql+psycopg://nobody:wrong@127.0.0.1:1/none")
    BrokenSession = sessionmaker(bind=broken)

    def override() -> Iterator[Session]:
        db = BrokenSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override
    try:
        with TestClient(app) as c:
            res = c.get("/api/health")
    finally:
        app.dependency_overrides.clear()

    assert res.status_code == 503
    assert res.json()["database"] == "error"
