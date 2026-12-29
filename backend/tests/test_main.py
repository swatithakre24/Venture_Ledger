from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app


def test_app_startup_needs_no_legacy_database_server(monkeypatch, tmp_path):
    monkeypatch.setattr(
        settings,
        "RUNS_DB_PATH",
        str(tmp_path / "startup.sqlite3"),
    )

    with TestClient(app):
        pass
