"""Migrations must match the models and be reversible."""

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.db.base import Base
from app.models import Label, Project
from tests.conftest import alembic_config


def test_tables_exist(engine: Engine) -> None:
    tables = set(inspect(engine).get_table_names())
    assert {"projects", "labels", "images", "annotations", "work_sessions", "alembic_version"} <= tables


def test_models_match_migrations(engine: Engine) -> None:
    """Autogenerate finds no differences => nobody forgot to write a migration."""
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == [], f"Models and migrations differ: {diff}"


def test_downgrade_then_upgrade(engine: Engine, database_url: str) -> None:
    cfg = alembic_config(database_url)

    def tables() -> list[str]:
        eng = create_engine(database_url)
        try:
            return inspect(eng).get_table_names()
        finally:
            eng.dispose()  # close connections (avoids ResourceWarnings)

    command.downgrade(cfg, "base")
    assert "projects" not in tables()
    command.upgrade(cfg, "head")
    assert "projects" in tables()


def test_deleting_project_cascades_to_labels(db_session: Session) -> None:
    project = Project(name="cascade-test")
    project.labels.append(Label(name="thing", color="#112233", position=0))
    db_session.add(project)
    db_session.commit()
    label_id = project.labels[0].id

    db_session.delete(project)
    db_session.commit()
    assert db_session.get(Label, label_id) is None
