"""Append-only event log (SQLite) + in-process pub/sub for SSE.

Inspired by OpenHands' EventStream: every action and observation is one
immutable event (id / task_id / timestamp / agent / kind / payload).
It is the single source of truth for a task run: the API replays it for
late subscribers and the frontend receives it live over SSE.

The table is append-only by convention: nothing in this codebase ever
UPDATEs or DELETEs rows.
"""

from __future__ import annotations

import json
import queue
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "events.db"

_lock = threading.Lock()
_subscribers: dict[str, list[queue.Queue]] = {}


def _connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS events (
            id TEXT PRIMARY KEY,
            task_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            ts REAL NOT NULL,
            agent TEXT NOT NULL,
            kind TEXT NOT NULL,
            payload TEXT NOT NULL
        )"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_task_seq ON events(task_id, seq)")
    conn.commit()
    return conn


def append(task_id: str, agent: str, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Append one immutable event and fan it out to live subscribers."""
    event = {
        "id": str(uuid.uuid4()),
        "task_id": task_id,
        "ts": time.time(),
        "agent": agent,
        "kind": kind,
        "payload": payload,
    }
    with _lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM events WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            event["seq"] = int(row[0]) + 1
            conn.execute(
                "INSERT INTO events (id, task_id, seq, ts, agent, kind, payload)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    event["id"],
                    task_id,
                    event["seq"],
                    event["ts"],
                    agent,
                    kind,
                    json.dumps(payload, ensure_ascii=False),
                ),
            )
            conn.commit()
        finally:
            conn.close()
        for q in list(_subscribers.get(task_id, [])):
            q.put(event)
    return event


def list_events(task_id: str) -> list[dict[str, Any]]:
    """Replay all events of a task, in order."""
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT id, task_id, seq, ts, agent, kind, payload FROM events"
            " WHERE task_id = ? ORDER BY seq ASC",
            (task_id,),
        ).fetchall()
    finally:
        conn.close()
    out = []
    for row in rows:
        out.append(
            {
                "id": row[0],
                "task_id": row[1],
                "seq": row[2],
                "ts": row[3],
                "agent": row[4],
                "kind": row[5],
                "payload": json.loads(row[6]),
            }
        )
    return out


def subscribe(task_id: str) -> queue.Queue:
    """Return a queue that receives every future event of this task."""
    q: queue.Queue = queue.Queue()
    with _lock:
        _subscribers.setdefault(task_id, []).append(q)
    return q


def unsubscribe(task_id: str, q: queue.Queue) -> None:
    with _lock:
        subs = _subscribers.get(task_id, [])
        if q in subs:
            subs.remove(q)
