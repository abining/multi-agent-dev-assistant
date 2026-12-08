"""Event log tests: append-only, ordered replay."""

from app import events


def test_append_and_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(events, "DB_PATH", tmp_path / "events.db")
    monkeypatch.setattr(events, "DATA_DIR", tmp_path)
    task = "task-test-events"
    events.append(task, "planner", "agent_start", {"x": 1})
    events.append(task, "coder", "tool_call", {"tool": "run_tests"})
    events.append(task, "reviewer", "agent_end", {"approved": True})
    rows = events.list_events(task)
    assert [r["seq"] for r in rows] == [1, 2, 3]
    assert [r["agent"] for r in rows] == ["planner", "coder", "reviewer"]
    assert rows[0]["payload"] == {"x": 1}
    # other tasks are isolated
    assert events.list_events("someone-else") == []
