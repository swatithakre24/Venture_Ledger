"""Print the ten newest saved analyses without exposing report bodies."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.v2.persistence import list_runs


async def main() -> None:
    runs = await list_runs(limit=10)
    print("run_id | idea | nodes ok | verdict | confidence | frontend URL")
    for run in runs:
        confidence = run["confidence"]
        confidence_text = (
            f"{float(confidence):.1%}"
            if isinstance(confidence, (int, float))
            else "n/a"
        )
        print(
            f"{run['run_id']} | {run['idea']} | {run['nodes_ok']}/9 | "
            f"{run['verdict'] or 'n/a'} | {confidence_text} | "
            f"http://localhost:3000/runs/{run['run_id']}"
        )


if __name__ == "__main__":
    asyncio.run(main())
