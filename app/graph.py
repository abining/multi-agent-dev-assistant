"""LangGraph StateGraph: Supervisor -> Planner / Coder / Reviewer -> approval.

Flow (every worker returns to the Supervisor for re-routing)::

    START -> supervisor --planner--> planner --\
                 ^                              |
                 |--coder---- coder ------------|
                 |                              |
                 |--reviewer- reviewer ----------|
                 |                              |
                 |--approval- approval -> END   |
                 └--end----------------------> END

Human approval interrupt: before anything leaves the sandbox
(merging / running commands outside the workdir), the approval node
calls ``interrupt()`` and the run pauses until a human approves or
rejects it via the API. In eval runs (``auto_approve=True``) the node
approves itself so the benchmark can run unattended.
"""

from __future__ import annotations

import time
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .agents import coder_node, planner_node, reviewer_node, route, supervisor_node
from .agents.common import emit
from .state import AgentState


def approval_node(state: AgentState) -> dict[str, Any]:
    task_id = state["task_id"]
    if state.get("auto_approve"):
        emit(task_id, "approval", "approval_granted", {"mode": "auto"})
        return {"status": "approved", "finished_at": time.time()}
    # On resume LangGraph re-runs this node from the top; don't log the
    # same request twice.
    from . import events as _events

    already_asked = any(
        e["kind"] == "approval_requested"
        for e in _events.list_events(task_id)
        if e["agent"] == "approval"
    )
    if not already_asked:
        emit(
            task_id,
            "approval",
            "approval_requested",
            {"diff_lines": len(state.get("diff", "").splitlines())},
        )
    # Pause here. The API resumes the run with Command(resume=...).
    decision = interrupt(
        {
            "type": "approval_required",
            "task_id": task_id,
            "diff": state.get("diff", ""),
            "test_passed": state.get("test_passed"),
        }
    )
    if decision == "approved":
        emit(task_id, "approval", "approval_granted", {"mode": "human"})
        return {"status": "approved", "finished_at": time.time()}
    emit(task_id, "approval", "approval_rejected", {"mode": "human"})
    return {"status": "rejected", "finished_at": time.time()}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("planner", planner_node)
    graph.add_node("coder", coder_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("approval", approval_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route,
        {
            "planner": "planner",
            "coder": "coder",
            "reviewer": "reviewer",
            "approval": "approval",
            "end": END,
        },
    )
    graph.add_edge("planner", "supervisor")
    graph.add_edge("coder", "supervisor")
    graph.add_edge("reviewer", "supervisor")
    graph.add_edge("approval", END)
    return graph.compile(checkpointer=MemorySaver())


# One compiled graph for the process; thread_id isolates each task run.
GRAPH = build_graph()


def thread_config(task_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": task_id}}


def resume_command(decision: str) -> Command:
    return Command(resume=decision)
