"""Supervisor node + routing: the LangGraph Supervisor pattern.

After every worker finishes, control returns here and the Supervisor
decides who runs next from the state -- never from a worker's own
say-so. This is what keeps the loop from running away: the routing
table is the only place that can send work back to the Coder, and it
stops after 3 review rounds.
"""

from __future__ import annotations

from typing import Any

from ..state import AgentState
from .common import emit

MAX_REVIEW_ROUNDS = 3


def supervisor_node(state: AgentState) -> dict[str, Any]:
    task_id = state["task_id"]
    status = state.get("status", "created")
    rounds = state.get("rounds", 0)

    if not state.get("plan"):
        nxt = "planner"
    elif status == "planned":
        nxt = "coder"
    elif status == "coded":
        nxt = "reviewer"
    elif status == "changes_requested":
        if rounds < MAX_REVIEW_ROUNDS:
            nxt = "coder"
        else:
            nxt = "end"
            status = "needs_human"
    elif status == "review_passed":
        nxt = "approval"
    else:  # approved / rejected / needs_human / failed / anything else
        nxt = "end"

    emit(
        task_id,
        "supervisor",
        "decision",
        {"status": status, "rounds": rounds, "next": nxt},
    )
    update: dict[str, Any] = {"next": nxt}
    if status != state.get("status"):
        update["status"] = status
    return update


def route(state: AgentState) -> str:
    """Conditional-edge function: read the Supervisor's decision."""
    return state.get("next", "end")
