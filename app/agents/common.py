"""Shared helpers for the agent nodes."""

from __future__ import annotations

import difflib
from typing import Any, Callable

from .. import events
from ..sandbox import Sandbox

MAX_FILE_BYTES = 200_000


def emit(task_id: str, agent: str, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    return events.append(task_id, agent, kind, payload)


def make_emitter(task_id: str, agent: str) -> Callable:
    """An emit callback the repair engine can use for tool-call events."""

    def _emit(kind: str, payload: dict[str, Any]):
        events.append(task_id, agent, kind, payload)

    return _emit


def snapshot_files(sb: Sandbox) -> dict[str, str]:
    """Read all (small, text) files of the workdir into memory."""
    out: dict[str, str] = {}
    for rel in sb.list_files():
        try:
            p = sb.resolve(rel)
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
            out[rel] = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError, ValueError):
            continue
    return out


def compute_diff(old: dict[str, str], new: dict[str, str]) -> str:
    """Unified diff between two workdir snapshots."""
    chunks: list[str] = []
    for path in sorted(set(old) | set(new)):
        before = old.get(path, "")
        after = new.get(path, "")
        if before == after:
            continue
        chunks.extend(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                after.splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
            )
        )
    return "".join(chunks)
