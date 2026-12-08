"""FastAPI entrypoint: HTTP + SSE for the multi-agent demo.

Endpoints:
- POST /v1/tasks            create a task, run the graph in background
- GET  /v1/tasks            list tasks (newest first)
- GET  /v1/tasks/{id}       task status, plan, diff, review, test output
- GET  /v1/tasks/{id}/events  SSE: replay the event log, then stream live
- POST /v1/tasks/{id}/approve  resume a run paused at the approval interrupt
- GET  /health              liveness
- GET  /                    minimal SSE demo page

Run with:  uvicorn app.main:app --port 8000   (from the demo directory)
"""

from __future__ import annotations

import asyncio
import json
import queue
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import events
from .agents.common import snapshot_files
from .graph import GRAPH, resume_command, thread_config
from .llm import get_llm
from .sandbox import Sandbox

BASE_DIR = Path(__file__).resolve().parent.parent
WORKSPACES_DIR = BASE_DIR / "data" / "workspaces"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="multi-agent-demo", version="0.1.0")

# task_id -> run record (in-memory; the event log in SQLite is the durable part)
RUNS: dict[str, dict] = {}


class CreateTaskRequest(BaseModel):
    description: str = Field(..., min_length=1)
    files: dict[str, str] = Field(default_factory=dict)
    auto_approve: bool = False


class ApproveRequest(BaseModel):
    decision: str = Field(..., pattern="^(approved|rejected)$")


def _new_workdir(task_id: str) -> Path:
    wd = WORKSPACES_DIR / task_id
    wd.mkdir(parents=True, exist_ok=True)
    return wd


def _public_state(task_id: str) -> dict:
    run = RUNS.get(task_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown task {task_id}")
    state = run.get("state") or {}
    return {
        "task_id": task_id,
        "status": run["status"],
        "description": run["description"],
        "llm_mode": run["llm_mode"],
        "created_at": run["created_at"],
        "finished_at": state.get("finished_at"),
        "plan": state.get("plan", []),
        "diff": state.get("diff", ""),
        "review_comments": state.get("review_comments", []),
        "rounds": state.get("rounds", 0),
        "test_passed": state.get("test_passed"),
        "test_output": state.get("test_output", ""),
        "attempts": state.get("attempts", 0),
        "workdir": str(run["workdir"]),
        "error": state.get("error"),
    }


async def _run_graph(task_id: str, initial_state: dict, resume: bool = False, decision: str | None = None):
    run = RUNS[task_id]
    config = thread_config(task_id)
    try:
        if resume:
            result = await GRAPH.ainvoke(resume_command(decision or "approved"), config)
        else:
            result = await GRAPH.ainvoke(initial_state, config)
    except Exception as exc:  # noqa: BLE001 - surface the failure on the task
        run["status"] = "failed"
        events.append(task_id, "system", "error", {"message": str(exc)})
        return
    run["state"] = {k: v for k, v in result.items() if not k.startswith("__")}
    if result.get("__interrupt__"):
        run["status"] = "awaiting_approval"
    else:
        run["status"] = result.get("status", "done")


@app.post("/v1/tasks", status_code=202)
async def create_task(req: CreateTaskRequest):
    task_id = uuid.uuid4().hex[:12]
    workdir = _new_workdir(task_id)
    sb = Sandbox(workdir)
    for rel, content in req.files.items():
        sb.write_text(rel, content)
    llm = get_llm()
    initial_state = {
        "task_id": task_id,
        "description": req.description,
        "workdir": str(workdir),
        "auto_approve": req.auto_approve,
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
    RUNS[task_id] = {
        "status": "running",
        "description": req.description,
        "llm_mode": llm.name,
        "created_at": time.time(),
        "workdir": workdir,
        "state": dict(initial_state),
    }
    events.append(task_id, "system", "task_created", {"description": req.description, "llm_mode": llm.name})
    asyncio.create_task(_run_graph(task_id, initial_state))
    return {"task_id": task_id, "status": "running"}


@app.get("/v1/tasks")
async def list_tasks():
    return [
        {"task_id": tid, "status": r["status"], "description": r["description"], "created_at": r["created_at"]}
        for tid, r in sorted(RUNS.items(), key=lambda kv: kv[1]["created_at"], reverse=True)
    ]


@app.get("/v1/tasks/{task_id}")
async def get_task(task_id: str):
    return _public_state(task_id)


@app.post("/v1/tasks/{task_id}/approve")
async def approve_task(task_id: str, req: ApproveRequest):
    run = RUNS.get(task_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown task {task_id}")
    if run["status"] != "awaiting_approval":
        raise HTTPException(status_code=409, detail=f"task is {run['status']}, not awaiting approval")
    run["status"] = "running"
    asyncio.create_task(_run_graph(task_id, {}, resume=True, decision=req.decision))
    return {"task_id": task_id, "status": "running", "decision": req.decision}


@app.get("/v1/tasks/{task_id}/events")
async def stream_events(task_id: str):
    if task_id not in RUNS:
        raise HTTPException(status_code=404, detail=f"unknown task {task_id}")

    async def gen():
        # Replay first, then stream live.
        for ev in events.list_events(task_id):
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        q: queue.Queue = events.subscribe(task_id)
        try:
            while True:
                try:
                    ev = q.get(timeout=15)
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except queue.Empty:
                    yield ": heartbeat\n\n"
                    run = RUNS.get(task_id)
                    if run and run["status"] in ("approved", "rejected", "needs_human", "failed"):
                        break
        finally:
            events.unsubscribe(task_id, q)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {"status": "ok", "llm_mode": get_llm().name}


@app.get("/", response_class=HTMLResponse)
async def index():
    page = STATIC_DIR / "index.html"
    if page.exists():
        return page.read_text(encoding="utf-8")
    return "<h1>multi-agent-demo</h1><p>POST /v1/tasks to start.</p>"
