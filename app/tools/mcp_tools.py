"""MCP-style tool registry.

Tools are the only way agents touch the outside world (files, commands,
tests). Each tool is a dict with a name, a human description, a JSON
Schema for its arguments (the shape an MCP server would expose), and a
handler that runs against a Sandbox. Nothing here executes on the host
directly: file paths are confined to the task workdir and commands go
through the sandbox whitelist.
"""

from __future__ import annotations

from typing import Any, Callable

from ..sandbox import CommandResult, Sandbox

ToolHandler = Callable[[Sandbox, dict[str, Any]], dict[str, Any]]


def _ok(result: Any = None, **extra: Any) -> dict[str, Any]:
    return {"ok": True, "result": result, **extra}


def _err(message: str) -> dict[str, Any]:
    return {"ok": False, "error": message}


def _read_file(sb: Sandbox, args: dict[str, Any]) -> dict[str, Any]:
    try:
        return _ok(sb.read_text(args["path"]))
    except (OSError, ValueError) as exc:
        return _err(str(exc))


def _write_file(sb: Sandbox, args: dict[str, Any]) -> dict[str, Any]:
    try:
        p = sb.write_text(args["path"], args["content"])
        return _ok({"path": str(p.relative_to(sb.workdir)), "bytes": len(args["content"])})
    except (OSError, ValueError) as exc:
        return _err(str(exc))


def _list_files(sb: Sandbox, args: dict[str, Any]) -> dict[str, Any]:
    return _ok(sb.list_files())


def _run_command(sb: Sandbox, args: dict[str, Any]) -> dict[str, Any]:
    res: CommandResult = sb.run(list(args["command"]), timeout=args.get("timeout"))
    return {
        "ok": res.ok,
        "result": {
            "returncode": res.returncode,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "timed_out": res.timed_out,
            "blocked": res.blocked,
        },
    }


def _run_tests(sb: Sandbox, args: dict[str, Any]) -> dict[str, Any]:
    res = sb.run_tests(args.get("path"))
    return {
        "ok": res.ok,
        "result": {
            "returncode": res.returncode,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "timed_out": res.timed_out,
        },
    }


TOOLS: dict[str, dict[str, Any]] = {
    "read_file": {
        "description": "Read a UTF-8 text file inside the task workdir.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        "handler": _read_file,
    },
    "write_file": {
        "description": "Create or overwrite a text file inside the task workdir.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
        "handler": _write_file,
    },
    "list_files": {
        "description": "List all files in the task workdir (relative paths).",
        "input_schema": {"type": "object", "properties": {}},
        "handler": _list_files,
    },
    "run_command": {
        "description": (
            "Run a whitelisted command (python / python3 / pytest) inside the "
            "sandboxed workdir. No shell, no network, hard timeout."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "array", "items": {"type": "string"}},
                "timeout": {"type": "integer"},
            },
            "required": ["command"],
        },
        "handler": _run_command,
    },
    "run_tests": {
        "description": "Run pytest inside the sandboxed workdir (optionally one file).",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
        },
        "handler": _run_tests,
    },
}


def call_tool(sb: Sandbox, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Dispatch one tool call; unknown tools fail closed."""
    tool = TOOLS.get(name)
    if tool is None:
        return _err(f"unknown tool: {name!r}")
    return tool["handler"](sb, args)


def tool_schemas() -> dict[str, Any]:
    """JSON Schemas of all tools (what an MCP client would see)."""
    return {
        name: {"description": t["description"], "input_schema": t["input_schema"]}
        for name, t in TOOLS.items()
    }
