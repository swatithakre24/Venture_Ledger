from collections.abc import Sequence
from collections.abc import Mapping

from app.core_logic.state import Issue


_RETRYABLE_NODES = {
    "market", "competitors", "product", "finance", "risk",
}

_REQUIRED_UPSTREAM = {
    "market": {"planner"},
    "competitors": {"planner"},
    "product": {"planner", "market", "competitors"},
    "finance": {"product"},
    "risk": {"planner", "market", "competitors", "product"},
}


def nodes_to_retry(
    issues: Sequence[Issue],
    retry_count: int,
    node_status: Mapping[str, str],
    available_nodes: set[str],
) -> list[str]:
    """Retry only healthy blocker targets whose required upstream exists."""
    if retry_count >= 1:
        return []
    return list(dict.fromkeys(
        issue.target_node
        for issue in issues
        if issue.severity == "blocker"
        and issue.target_node in _RETRYABLE_NODES
        and node_status.get(issue.target_node) == "ok"
        and _REQUIRED_UPSTREAM[issue.target_node] <= available_nodes
    ))
