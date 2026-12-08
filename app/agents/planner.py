"""Planner node: split the task into a structured JSON plan.

Borrowed from MetaGPT's PM/Architect idea: the plan is a list of
subtasks with ids, kinds and file lists -- structured output, not free
prose -- so downstream agents cannot misread it.
"""

from __future__ import annotations

from typing import Any

from ..llm import get_llm
from ..sandbox import Sandbox
from ..state import AgentState
from .common import emit, snapshot_files


def planner_node(state: AgentState) -> dict[str, Any]:
    task_id = state["task_id"]
    emit(task_id, "planner", "agent_start", {"description": state["description"]})
    sb = Sandbox(state["workdir"])
    files = snapshot_files(sb)
    llm = get_llm()
    result = llm.plan(state["description"], files)
    plan = [dict(s) for s in result.subtasks]
    emit(
        task_id,
        "planner",
        "agent_end",
        {"llm": llm.name, "plan": plan},
    )
    return {"plan": plan, "status": "planned"}
