"""Eval runner: run all 12 tasks through the graph, verify, record real numbers.

Usage:
    python eval/run_eval.py [--only TASK_ID] [--out DIR]

Each task gets a fresh workdir under data/workspaces/. The graph runs
with auto_approve=True (no human in the loop for benchmarks). After the
run the harness verifies the task independently of the agent's own
claims: it re-runs pytest in the sandbox and, for tests-tasks, counts
the collected tests. Results go to eval/results/results-<ts>.json and
eval/results/latest.json. Nothing here is invented: a task that does
not verify is recorded as failed with the reason attached.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import events  # noqa: E402
from app.agents.common import snapshot_files  # noqa: E402
from app.graph import GRAPH, thread_config  # noqa: E402
from app.llm import get_llm  # noqa: E402
from app.sandbox import Sandbox  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent
TASKS_FILE = BASE_DIR / "eval" / "tasks.yaml"
RESULTS_DIR = BASE_DIR / "eval" / "results"


def verify_task(sb: Sandbox, verify: dict) -> tuple[bool, str]:
    """Independent verification: re-run pytest in the sandbox."""
    target = verify.get("pytest")
    res = sb.run_tests(target)
    output = (res.stdout + "\n" + res.stderr).strip()
    if res.returncode != 0:
        return False, f"pytest failed (exit {res.returncode}):\n{output[-1500:]}"
    min_tests = verify.get("min_tests")
    if min_tests:
        collect = sb.run(["pytest", "--collect-only", "-q", target])
        n = len([ln for ln in collect.stdout.splitlines() if "::test_" in ln])
        if n < min_tests:
            return False, f"only {n} tests collected, expected >= {min_tests}"
    return True, output[-500:]


async def run_one(task: dict, stamp: str) -> dict:
    task_id = f"eval-{task['id']}-{stamp}"
    workdir = BASE_DIR / "data" / "workspaces" / task_id
    sb = Sandbox(workdir)
    for rel, content in task.get("initial_files", {}).items():
        sb.write_text(rel, content)
    for rel, content in task.get("hidden_tests", {}).items():
        sb.write_text(rel, content)

    llm = get_llm()
    initial_state = {
        "task_id": task_id,
        "description": task["description"],
        "workdir": str(workdir),
        "auto_approve": True,
        "llm_mode": llm.name,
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
    events.append(task_id, "system", "task_created", {"description": task["description"], "llm_mode": llm.name})
    t0 = time.time()
    try:
        result = await GRAPH.ainvoke(initial_state, thread_config(task_id))
    except Exception as exc:  # noqa: BLE001
        return {
            "id": task["id"],
            "category": task["category"],
            "success": False,
            "duration_s": round(time.time() - t0, 2),
            "rounds": 0,
            "attempts": 0,
            "tokens": llm.tokens_used,
            "final_status": "error",
            "reason": f"graph raised: {exc}",
        }
    duration = time.time() - t0
    state = {k: v for k, v in result.items() if not k.startswith("__")}
    ok, verify_note = verify_task(sb, task["verify"])
    final_status = state.get("status", "?")
    reason = ""
    if not ok:
        reason = verify_note
    elif final_status in ("needs_human", "failed"):
        ok = False
        reason = f"graph ended as {final_status} despite verification passing"
    return {
        "id": task["id"],
        "category": task["category"],
        "success": bool(ok),
        "duration_s": round(duration, 2),
        "rounds": state.get("rounds", 0),
        "attempts": state.get("attempts", 0),
        "tokens": llm.tokens_used,
        "final_status": final_status,
        "diff_lines": len(state.get("diff", "").splitlines()),
        "reason": reason,
        "verify_note": verify_note if ok else "",
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="run a single task id")
    ap.add_argument("--out", default=str(RESULTS_DIR))
    args = ap.parse_args()

    tasks = yaml.safe_load(TASKS_FILE.read_text(encoding="utf-8"))["tasks"]
    if args.only:
        tasks = [t for t in tasks if t["id"] == args.only]
        if not tasks:
            print(f"no task {args.only!r}")
            sys.exit(1)

    llm = get_llm()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    print(f"llm_mode={llm.name} tasks={len(tasks)} stamp={stamp}")
    results = []
    for task in tasks:
        print(f"[{task['id']}] ({task['category']}) ... ", end="", flush=True)
        r = await run_one(task, stamp)
        results.append(r)
        mark = "PASS" if r["success"] else "FAIL"
        print(f"{mark} {r['duration_s']}s rounds={r['rounds']} attempts={r['attempts']} status={r['final_status']}")
        if not r["success"]:
            print(f"    reason: {r['reason'][:400]}")

    n = len(results)
    passed = sum(1 for r in results if r["success"])
    summary = {
        "timestamp": stamp,
        "llm_mode": llm.name,
        "total": n,
        "passed": passed,
        "success_rate": round(passed / n, 4) if n else 0,
        "avg_rounds": round(sum(r["rounds"] for r in results) / n, 2) if n else 0,
        "avg_duration_s": round(sum(r["duration_s"] for r in results) / n, 2) if n else 0,
        "avg_attempts": round(sum(r["attempts"] for r in results) / n, 2) if n else 0,
        "total_tokens": sum(r["tokens"] for r in results),
        "note": "Tokens are 0 in mock mode: no model call is made. "
        "Set OPENAI_API_KEY + LLM_MODE=openai to measure real token cost.",
        "results": results,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"results-{stamp}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "latest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print()
    print(f"passed {passed}/{n} = {summary['success_rate'] * 100:.1f}%  "
          f"avg_rounds={summary['avg_rounds']}  avg_duration={summary['avg_duration_s']}s  "
          f"tokens={summary['total_tokens']}")
    print(f"results: {out_dir / f'results-{stamp}.json'}")


if __name__ == "__main__":
    asyncio.run(main())
