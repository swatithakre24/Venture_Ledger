from functools import lru_cache, partial
from typing import Any, Callable

from app.core.config import settings
from app.graph.graph import build_graph
from app.llm import get_llm_chain, structured_call
from app.tools import google_trends, hacker_news, read_url, web_search


GraphFactory = Callable[[], Any]


@lru_cache(maxsize=1)
def _build_graph_once():
    tools = {
        "web_search": web_search,
        "read_url": read_url,
        "hacker_news": hacker_news,
        "google_trends": google_trends,
    }
    llms = get_llm_chain()
    llm_call = partial(structured_call, llms[0], fallback_llms=llms[1:])
    return build_graph(llm_call, tools)


def get_graph_factory() -> GraphFactory:
    return _build_graph_once


def get_runs_db_path() -> str:
    return settings.RUNS_DB_PATH


def get_run_limit() -> int:
    return settings.MAX_CONCURRENT_RUNS
