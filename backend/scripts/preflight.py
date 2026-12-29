"""Check local services and saved-run readiness without exposing credentials."""

import json
import socket
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT.parent / "frontend"


def _database_path() -> Path:
    path = Path(settings.RUNS_DB_PATH)
    return path if path.is_absolute() else ROOT / path


def _check_port(port: int) -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        try:
            server.bind(("127.0.0.1", port))
        except OSError:
            return f"OK: port {port} is in use."
    return f"OK: port {port} is free."


def _saved_run_health() -> tuple[bool, int, str]:
    path = _database_path()
    if not path.is_file():
        return False, 0, f"runs database not found: {path}"
    try:
        with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
            cursor = db.execute(
                "SELECT report_json FROM runs WHERE report_json IS NOT NULL"
            )
            count = 0
            for (raw_report,) in cursor:
                report = json.loads(raw_report)
                statuses = report.get("node_status", {}) if isinstance(report, dict) else {}
                if len(statuses) == 9 and all(
                    status == "ok" for status in statuses.values()
                ):
                    count += 1
        return True, count, ""
    except (sqlite3.Error, OSError, json.JSONDecodeError) as exc:
        return False, 0, f"{type(exc).__name__}: {exc}"


def main() -> int:
    checks = [
        (
            settings.llm_configured,
            "LLM credential configured",
        ),
        (
            bool((settings.TAVILY_API_KEY or "").strip()),
            "TAVILY_API_KEY configured",
        ),
    ]
    failed = False
    for passed, label in checks:
        print(f"{'OK' if passed else 'FAIL'}: {label}")
        failed = failed or not passed

    for port in (8000, 3000):
        print(_check_port(port))

    for path, label in (
        (FRONTEND / "node_modules", "frontend node_modules present"),
        (FRONTEND / ".next" / "BUILD_ID", "frontend production build present"),
    ):
        passed = path.exists()
        print(f"{'OK' if passed else 'FAIL'}: {label}")
        failed = failed or not passed

    readable, healthy_count, detail = _saved_run_health()
    print(f"{'OK' if readable else 'FAIL'}: runs table readable")
    if detail:
        print(f"  {detail}")
    print(f"Saved runs with 9/9 nodes ok: {healthy_count}")
    return 1 if failed or not readable else 0


if __name__ == "__main__":
    raise SystemExit(main())
