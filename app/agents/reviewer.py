"""Reviewer node: audit the diff, send it back with specifics or approve.

Borrowed from ChatDev's Reviewer: a review is only useful if it names
the file, the line and how to fix it. A vague "something is wrong" is
treated as no review at all. After 3 failed review rounds the
Supervisor stops the loop and marks the task as needing a human.
"""

from __future__ import annotations

from typing import Any

from ..llm import get_llm
from ..sandbox import Sandbox
from ..state import AgentState
from .common import emit


def reviewer_node(state: AgentState) -> dict[str, Any]:
    task_id = state["task_id"]
    emit(task_id, "reviewer", "agent_start", {"round": state.get("rounds", 0) + 1})
    llm = get_llm()
    result = llm.review(
        state["description"],
        state.get("diff", ""),
        state.get("test_output", ""),
        state.get("test_passed"),
        ctx={"sandbox": Sandbox(state["workdir"]), "task_id": task_id},
    )
    issues = [dict(i) for i in result.issues]
    if issues:
        rounds = state.get("rounds", 0) + 1
        status = "changes_requested"
    else:
        rounds = state.get("rounds", 0)
        status = "review_passed"
    emit(
        task_id,
        "reviewer",
        "agent_end",
        {"llm": llm.name, "approved": not issues, "issues": issues, "rounds": rounds},
    )
    return {"review_comments": issues, "rounds": rounds, "status": status}
