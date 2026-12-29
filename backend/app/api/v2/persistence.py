import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

import aiosqlite

from app.core.config import settings


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path(db_path: str | Path | None) -> str:
    return str(db_path if db_path is not None else settings.RUNS_DB_PATH)


async def initialize_runs_database(db_path: str | Path | None = None) -> None:
    path = _path(db_path)
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(path) as db:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                idea TEXT NOT NULL,
                status TEXT NOT NULL
                    CHECK (status IN ('running', 'completed', 'failed')),
                created_at TEXT NOT NULL,
                finished_at TEXT,
                report_json TEXT,
                error TEXT
            )
            """
        )
        await db.commit()


async def create_run(
    idea: str,
    db_path: str | Path | None = None,
) -> str:
    run_id = str(uuid4())
    async with aiosqlite.connect(_path(db_path)) as db:
        await db.execute(
            """
            INSERT INTO runs (run_id, idea, status, created_at)
            VALUES (?, ?, 'running', ?)
            """,
            (run_id, idea, _timestamp()),
        )
        await db.commit()
    return run_id


async def finish_run(
    run_id: str,
    status: Literal["completed", "failed"],
    *,
    report: object | None = None,
    error: str | None = None,
    db_path: str | Path | None = None,
) -> None:
    report_json = (
        json.dumps(report, ensure_ascii=False, separators=(",", ":"))
        if report is not None
        else None
    )
    async with aiosqlite.connect(_path(db_path)) as db:
        cursor = await db.execute(
            """
            UPDATE runs
            SET status = ?, finished_at = ?, report_json = ?, error = ?
            WHERE run_id = ?
            """,
            (status, _timestamp(), report_json, error, run_id),
        )
        if cursor.rowcount != 1:
            raise LookupError(f"Run {run_id} was not found.")
        await db.commit()


async def get_run(
    run_id: str,
    db_path: str | Path | None = None,
) -> dict[str, object] | None:
    async with aiosqlite.connect(_path(db_path)) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            """
            SELECT run_id, idea, status, created_at, finished_at, report_json, error
            FROM runs
            WHERE run_id = ?
            """,
            (run_id,),
        )
        row = await cursor.fetchone()
    if row is None:
        return None
    result = dict(row)
    report_json = result.pop("report_json")
    result["report"] = json.loads(report_json) if report_json is not None else None
    return result


async def list_runs(
    limit: int = 20,
    db_path: str | Path | None = None,
) -> list[dict[str, object]]:
    if not 1 <= limit <= 100:
        raise ValueError("Run list limit must be between 1 and 100.")
    async with aiosqlite.connect(_path(db_path)) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            """
            SELECT run_id, idea, status, created_at, finished_at, report_json, error
            FROM runs
            ORDER BY created_at DESC, run_id DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = await cursor.fetchall()

    summaries: list[dict[str, object]] = []
    for row in rows:
        report = json.loads(row["report_json"]) if row["report_json"] else {}
        if not isinstance(report, dict):
            report = {}
        node_status = report.get("node_status")
        scorecard = report.get("scorecard")
        summaries.append({
            "run_id": row["run_id"],
            "idea": row["idea"],
            "status": row["status"],
            "created_at": row["created_at"],
            "finished_at": row["finished_at"],
            "nodes_ok": sum(
                status == "ok"
                for status in node_status.values()
            ) if isinstance(node_status, dict) else 0,
            "verdict": (
                scorecard.get("verdict")
                if isinstance(scorecard, dict)
                else None
            ),
            "confidence": (
                scorecard.get("data_confidence")
                if isinstance(scorecard, dict)
                else None
            ),
        })
    return summaries
