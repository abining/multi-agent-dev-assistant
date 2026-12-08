"""End-to-end graph test: Planner -> Coder -> Reviewer -> approval."""

import asyncio
import time

from app.agents.common import snapshot_files
from app.graph import GRAPH, thread_config
from app.sandbox import Sandbox


def _run(task_id, description, files, workdir):
    sb = Sandbox(workdir)
    for rel, content in files.items():
        sb.write_text(rel, content)
    state = {
        "task_id": task_id,
        "description": description,
        "workdir": str(workdir),
        "auto_approve": True,
        "llm_mode": "mock",
        "initial_files": snapshot_files(sb),
        "unfixable": False,
        "plan": [],
        "diff": "",
        "test_output": "",
        "test_passed": None,
        "review_comments": [],
        "rounds": 0,
        "status": "created",
        "next": "",
        "error": None,
        "started_at": time.time(),
        "finished_at": None,
        "attempts": 0,
    }
    return asyncio.run(GRAPH.ainvoke(state, thread_config(task_id)))


def test_graph_fixes_bug_end_to_end(tmp_path):
    result = _run(
        "test-graph-fix-add",
        "calc.py 里的 add(a, b) 返回了 a - b，导致 add(2, 3) 得到 -1。修复它，让 add 返回两数之和。",
        {
            "calc.py": "def add(a, b):\n    return a - b\n",
            "test_calc.py": "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        },
        tmp_path / "wd",
    )
    assert result["status"] == "approved", result
    assert result["test_passed"] is True
    assert "return a + b" in result["diff"]
    assert len(result["plan"]) >= 3
    assert result["review_comments"] == []


def test_graph_marks_unfixable_as_needs_human(tmp_path):
    result = _run(
        "test-graph-unfixable",
        "Fix add(a, b) so add(2, 3) == 5.",
        {
            "calc.py": "def add(a, b):\n    return 42\n",
            "test_calc.py": "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        },
        tmp_path / "wd",
    )
    assert result["status"] == "needs_human", result
    assert result["test_passed"] is False
    assert result["rounds"] == 3
