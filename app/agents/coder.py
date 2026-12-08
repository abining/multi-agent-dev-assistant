"""Coder node: edit code in the sandbox, run the tests, report a diff.

The node is backend-agnostic: it asks the configured LLM for edits and
applies them through the MCP tools. In mock mode the LLM's ``code()``
runs the deterministic repair engine (which already validates its edits
by running pytest); in OpenAI mode the LLM proposes file contents, the
node writes them, runs the tests, and feeds failures back for up to
3 attempts.
"""

from __future__ import annotations

from typing import Any

from ..llm import get_llm
from ..sandbox import Sandbox
from ..state import AgentState
from ..tools import call_tool
from .common import compute_diff, emit, make_emitter, snapshot_files

MAX_OUTER_ATTEMPTS = 3


def coder_node(state: AgentState) -> dict[str, Any]:
    task_id = state["task_id"]
    sb = Sandbox(state["workdir"])
    llm = get_llm()
    emit(
        task_id,
        "coder",
        "agent_start",
        {"llm": llm.name, "round": state.get("rounds", 0) + 1},
    )

    # A deterministic give-up from a previous round: re-running the same
    # search would produce the same failure, so skip straight to review.
    if state.get("unfixable"):
        emit(task_id, "coder", "agent_end", {"skipped": True, "reason": "unfixable"})
        return {
            "status": "coded",
            "test_passed": state.get("test_passed"),
            "test_output": state.get("test_output", ""),
        }

    files = snapshot_files(sb)
    test_output = state.get("test_output", "")
    test_passed: bool | None = None
    attempts = 0
    explanation = ""
    unfixable = False

    for attempt in range(1, MAX_OUTER_ATTEMPTS + 1):
        attempts = attempt
        result = llm.code(
            state["description"],
            files,
            test_output,
            ctx={
                "sandbox": sb,
                "task_id": task_id,
                "emit": make_emitter(task_id, "coder"),
            },
        )
        explanation = result.explanation
        # Apply edits the LLM proposed but did not apply itself
        # (OpenAI mode). Mock-mode edits are already on disk.
        for edit in result.edits:
            if "content" in edit:
                call_tool(sb, "write_file", {"path": edit["path"], "content": edit["content"]})
                emit(task_id, "coder", "tool_call", {"tool": "write_file", "args": {"path": edit["path"]}})
        # Full-suite run for the record, through the run_tests tool.
        res = call_tool(sb, "run_tests", {})
        test_output = (
            res["result"]["stdout"] + "\n" + res["result"]["stderr"]
        ).strip()
        test_passed = bool(res["ok"])
        emit(
            task_id,
            "coder",
            "test_result",
            {"passed": test_passed, "output_tail": "\n".join(test_output.splitlines()[-6:])},
        )
        # Mock mode already ran its own validated loop; one pass is enough.
        # Real-LLM mode retries with the failure output fed back.
        if test_passed or llm.name == "mock":
            unfixable = bool(llm.name == "mock" and not test_passed)
            break
        files = snapshot_files(sb)

    diff = compute_diff(state.get("initial_files", {}), snapshot_files(sb))
    emit(
        task_id,
        "coder",
        "agent_end",
        {"explanation": explanation, "test_passed": test_passed, "diff_lines": len(diff.splitlines())},
    )
    emit(task_id, "coder", "diff", {"diff": diff[:8000]})
    return {
        "diff": diff,
        "test_output": test_output,
        "test_passed": test_passed,
        "status": "coded",
        "attempts": attempts,
        "unfixable": unfixable,
    }
