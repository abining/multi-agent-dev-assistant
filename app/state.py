"""Shared agent state for the multi-agent graph.

All nodes read this state and return incremental updates. The design
follows the LangGraph Supervisor pattern: one shared TypedDict, a
Supervisor node that decides the next worker, and workers that return
to the Supervisor after each step.
"""

from __future__ import annotations

from typing import TypedDict


class SubTask(TypedDict, total=False):
    """One item of the Planner's structured output."""

    id: str
    title: str
    kind: str  # inspect | edit | test | review
    files: list[str]


class ReviewIssue(TypedDict, total=False):
    """One concrete, actionable review finding (file/line/how-to-fix)."""

    file: str
    line: int | None
    message: str
    suggestion: str


class AgentState(TypedDict, total=False):
    """State shared by every node in the graph."""

    task_id: str
    description: str
    workdir: str
    auto_approve: bool
    llm_mode: str  # "mock" or "openai"
    initial_files: dict[str, str]  # workdir snapshot before any agent edit
    unfixable: bool  # coder deterministically gave up; rework would not help

    plan: list[SubTask]
    diff: str
    test_output: str
    test_passed: bool | None
    review_comments: list[ReviewIssue]
    rounds: int  # reviewer -> coder round trips so far (max 3)

    status: str
    # created | planned | coded | changes_requested | review_passed
    # | awaiting_approval | approved | rejected | needs_human | failed
    next: str  # supervisor routing decision
    error: str | None
    started_at: float
    finished_at: float | None
    attempts: int  # coder attempts inside the current round
