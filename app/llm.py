"""Pluggable LLM layer.

Every agent talks to an ``LLM`` through three capability methods --
``plan`` / ``code`` / ``review`` -- never through raw prompt strings.
Two backends implement the same interface:

- :class:`MockLLM` (default, offline): deterministic, rule/AST-based.
  It really edits code and runs the tests (see :mod:`app.repair`),
  plans from the task text, and reviews by running checks. It reports
  0 tokens -- there is no model call behind it, and the README says so.
- :class:`OpenAILLM`: used when ``OPENAI_API_KEY`` is set (optionally
  with ``LLM_BASE_URL`` / ``LLM_MODEL`` for any OpenAI-compatible
  endpoint). Real model calls; token usage comes from the API response.

Set the backend with the ``LLM_MODE`` env var (``mock`` | ``openai``);
``openai`` without a key falls back to mock with a warning event.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from .repair import RepairEngine
from .sandbox import Sandbox

MAX_REVIEW_ROUNDS = 3


@dataclass
class PlanResult:
    subtasks: list[dict[str, Any]]


@dataclass
class CodeResult:
    # edits: {path, summary} and, for LLM-proposed edits not yet applied,
    # {path, summary, content} with the full new file content.
    edits: list[dict[str, str]]
    explanation: str
    test_passed: bool | None = None
    test_output: str = ""
    attempts: int = 0


@dataclass
class ReviewResult:
    issues: list[dict[str, Any]] = field(default_factory=list)

    @property
    def approved(self) -> bool:
        return not self.issues


class BaseLLM:
    name = "base"

    def plan(self, description: str, files: dict[str, str]) -> PlanResult:
        raise NotImplementedError

    def code(
        self,
        description: str,
        files: dict[str, str],
        test_output: str,
        ctx: dict[str, Any],
    ) -> CodeResult:
        raise NotImplementedError

    def review(
        self,
        description: str,
        diff: str,
        test_output: str,
        test_passed: bool | None,
        ctx: dict[str, Any],
    ) -> ReviewResult:
        raise NotImplementedError

    @property
    def tokens_used(self) -> int:
        return 0


# ---------------------------------------------------------------------------
# Mock LLM: deterministic, offline, honest about what it is.
# ---------------------------------------------------------------------------
class MockLLM(BaseLLM):
    name = "mock"

    def plan(self, description: str, files: dict[str, str]) -> PlanResult:
        """Split the task into a small structured plan (JSON, not prose)."""
        py_files = sorted(p for p in files if p.endswith(".py"))
        subtasks = [
            {
                "id": "inspect",
                "title": "Read the task and inspect the workdir files",
                "kind": "inspect",
                "files": py_files,
            },
            {
                "id": "implement",
                "title": "Implement the change described in the task",
                "kind": "edit",
                "files": py_files,
            },
            {
                "id": "test",
                "title": "Run the test suite in the sandbox and fix failures",
                "kind": "test",
                "files": [p for p in py_files if p.startswith("test_")],
            },
            {
                "id": "review",
                "title": "Hand the diff to the Reviewer",
                "kind": "review",
                "files": py_files,
            },
        ]
        return PlanResult(subtasks=subtasks)

    def code(
        self,
        description: str,
        files: dict[str, str],
        test_output: str,
        ctx: dict[str, Any],
    ) -> CodeResult:
        """Run the deterministic repair engine inside the sandbox."""
        sandbox: Sandbox = ctx["sandbox"]
        task_id: str = ctx["task_id"]
        emit: Callable | None = ctx.get("emit")
        engine = RepairEngine(sandbox, task_id, emit=emit)
        result = engine.run(description)
        return CodeResult(
            edits=result.edits,
            explanation=result.explanation,
            test_passed=result.test_passed,
            test_output=result.test_output,
            attempts=result.attempts,
        )

    def review(
        self,
        description: str,
        diff: str,
        test_output: str,
        test_passed: bool | None,
        ctx: dict[str, Any],
    ) -> ReviewResult:
        """Deterministic checks: diff non-empty, tests green, syntax valid."""
        issues: list[dict[str, Any]] = []
        if not diff.strip():
            issues.append(
                {
                    "file": "",
                    "line": None,
                    "message": "No code change was produced (empty diff).",
                    "suggestion": "Make the edit described in the task, then re-run the tests.",
                }
            )
        if test_passed is False:
            tail = "\n".join(test_output.strip().splitlines()[-8:])
            issues.append(
                {
                    "file": "",
                    "line": None,
                    "message": "The test suite still fails.",
                    "suggestion": f"Fix the failing tests:\n{tail}",
                }
            )
        if test_passed is None:
            issues.append(
                {
                    "file": "",
                    "line": None,
                    "message": "No test result was recorded.",
                    "suggestion": "Run the test suite in the sandbox before submitting.",
                }
            )
        # syntax check on every changed file
        for line in diff.splitlines():
            if line.startswith("+++ b/"):
                path = line[6:].strip()
                full = ctx["sandbox"].workdir / path
                if full.exists() and full.suffix == ".py":
                    try:
                        compile(full.read_text(encoding="utf-8"), str(full), "exec")
                    except SyntaxError as exc:
                        issues.append(
                            {
                                "file": path,
                                "line": exc.lineno,
                                "message": f"Syntax error: {exc.msg}",
                                "suggestion": "Fix the syntax error and re-run the tests.",
                            }
                        )
        return ReviewResult(issues=issues)


# ---------------------------------------------------------------------------
# OpenAI-compatible LLM (real model calls; only used with a key set).
# ---------------------------------------------------------------------------
class OpenAILLM(BaseLLM):
    name = "openai"

    def __init__(self):
        self.api_key = os.environ["OPENAI_API_KEY"]
        self.base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self._tokens = 0

    @property
    def tokens_used(self) -> int:
        return self._tokens

    def _chat(self, system: str, user: str, want_json: bool = True) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
        }
        if want_json:
            payload["response_format"] = {"type": "json_object"}
        with httpx.Client(timeout=120) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        usage = data.get("usage") or {}
        self._tokens += int(usage.get("total_tokens") or 0)
        return data["choices"][0]["message"]["content"]

    def plan(self, description: str, files: dict[str, str]) -> PlanResult:
        listing = "\n".join(f"- {p}" for p in sorted(files))
        out = self._chat(
            "You are a Planner agent. Reply with JSON only: "
            '{"subtasks": [{"id": str, "title": str, "kind": str, "files": [str]}]}. '
            "Split the task into 3-5 concrete subtasks.",
            f"Task: {description}\nFiles:\n{listing}",
        )
        return PlanResult(subtasks=json.loads(out)["subtasks"])

    def code(
        self,
        description: str,
        files: dict[str, str],
        test_output: str,
        ctx: dict[str, Any],
    ) -> CodeResult:
        dump = "\n\n".join(f"=== {p} ===\n{c}" for p, c in files.items())
        out = self._chat(
            "You are a Coder agent. Reply with JSON only: "
            '{"edits": [{"path": str, "content": str}], "explanation": str}. '
            "Write the full new content of each file you change. "
            "Only edit files inside the task workdir.",
            f"Task: {description}\n\nFiles:\n{dump}\n\nLast test output:\n{test_output or '(none)'}",
        )
        data = json.loads(out)
        return CodeResult(
            edits=[
                {"path": e["path"], "summary": "LLM edit", "content": e["content"]}
                for e in data.get("edits", [])
            ],
            explanation=data.get("explanation", ""),
            test_passed=None,
            test_output="",
        )

    def review(
        self,
        description: str,
        diff: str,
        test_output: str,
        test_passed: bool | None,
        ctx: dict[str, Any],
    ) -> ReviewResult:
        out = self._chat(
            "You are a Reviewer agent. Reply with JSON only: "
            '{"issues": [{"file": str, "line": number|null, "message": str, '
            '"suggestion": str}]}. Be specific: file, line, how to fix. '
            "Empty issues means approve.",
            f"Task: {description}\n\nDiff:\n{diff}\n\nTests passed: {test_passed}\n"
            f"Test output:\n{test_output}",
        )
        return ReviewResult(issues=json.loads(out).get("issues", []))


def get_llm() -> BaseLLM:
    """Pick the backend: openai only when a key is configured."""
    mode = os.environ.get("LLM_MODE", "mock").lower()
    if mode == "openai" and os.environ.get("OPENAI_API_KEY"):
        return OpenAILLM()
    return MockLLM()
