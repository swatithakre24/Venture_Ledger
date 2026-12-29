# Manual script: invokes the configured LLM fallback chain and evidence tools.
import argparse
import asyncio
import json
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.graph.graph import build_graph
from app.llm import get_llm_chain, structured_call
from app.tools import google_trends, hacker_news, read_url, web_search


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("idea", help="Startup idea to analyze")
    args = parser.parse_args()

    llms = get_llm_chain(temperature=0.2)
    llm_call = partial(structured_call, llms[0], fallback_llms=llms[1:])
    graph = build_graph(
        llm_call,
        {
            "web_search": web_search,
            "read_url": read_url,
            "hacker_news": hacker_news,
            "google_trends": google_trends,
        },
    )
    result = await graph.ainvoke({
        "idea": args.idea,
        "evidence": [],
        "issues": [],
        "node_status": {},
        "retry_count": 0,
    })
    report = result.get("report")
    print(json.dumps({
        "node_status": result.get("node_status", {}),
        "scorecard": (
            result["scorecard"].model_dump(mode="json")
            if result.get("scorecard")
            else None
        ),
        "report": report.model_dump(mode="json") if report else None,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
