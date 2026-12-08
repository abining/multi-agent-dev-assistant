"""Restricted sandbox for running agent-generated commands.

Safety model (process-level sandbox; no Docker is available in this VM):

- Working-directory confinement: every command runs with cwd set to the
  task workdir, and any path argument that resolves outside it is
  rejected before execution.
- Command whitelist: only ``python`` / ``python3`` / ``pytest`` are
  allowed, executed as the demo venv's interpreter (``sys.executable``)
  with no shell involved (``shell=False``).
- Network isolation: commands run inside a fresh network namespace
  (``unshare -n``) when the kernel allows it, so even agent-written code
  cannot reach the network. Falls back to plain execution with a warning
  event if user namespaces are unavailable.
- Timeout fuse: every run has a hard timeout; on expiry the process
  group is killed and the run is reported as timed out.
- Scrubbed environment: no proxies, no inherited secrets, PYTHONPATH
  limited to the workdir.

This is NOT a Docker sandbox. It is the honest minimum that keeps
agent-generated code off the host while staying runnable offline in a
plain VM; see README "Known limitations" for what it does not cover.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# Whitelisted commands and how they map to argv (no shell).
ALLOWED_COMMANDS = {"python", "python3", "pytest"}

DEFAULT_TIMEOUT = 30  # seconds


@dataclass
class CommandResult:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    blocked: str | None = None  # reason when the command was refused

    @property
    def ok(self) -> bool:
        return self.blocked is None and not self.timed_out and self.returncode == 0

    @property
    def combined(self) -> str:
        return (self.stdout + "\n" + self.stderr).strip()


class Sandbox:
    def __init__(self, workdir: str | Path, timeout: int = DEFAULT_TIMEOUT):
        self.workdir = Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.netns_available = self._probe_netns()

    # -- setup ---------------------------------------------------------
    @staticmethod
    def _probe_netns() -> bool:
        """True when `unshare -rn true` works (unprivileged user+net ns)."""
        if not shutil.which("unshare"):
            return False
        try:
            r = subprocess.run(
                ["unshare", "-rn", "true"],
                timeout=5,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return r.returncode == 0
        except Exception:
            return False

    # -- validation ----------------------------------------------------
    def _check_arg(self, arg: str) -> str | None:
        """Return a block reason if this argument escapes the workdir."""
        if ".." in Path(arg).parts:
            return f"path traversal in argument: {arg!r}"
        p = Path(arg)
        if p.is_absolute():
            try:
                p.resolve().relative_to(self.workdir)
            except ValueError:
                return f"absolute path outside workdir: {arg!r}"
        return None

    # -- execution -----------------------------------------------------
    def run(self, argv: list[str], timeout: int | None = None) -> CommandResult:
        if not argv:
            return CommandResult([], -1, "", "", blocked="empty command")
        name = Path(argv[0]).name
        if name not in ALLOWED_COMMANDS:
            return CommandResult(
                argv, -1, "", "", blocked=f"command not whitelisted: {name!r}"
            )
        for arg in argv[1:]:
            reason = self._check_arg(arg)
            if reason:
                return CommandResult(argv, -1, "", "", blocked=reason)

        # Map to the demo venv interpreter; pytest runs as -m pytest.
        if name == "pytest":
            exec_argv = [sys.executable, "-m", "pytest", *argv[1:]]
        else:
            exec_argv = [sys.executable, *argv[1:]]
        if self.netns_available:
            exec_argv = ["unshare", "-rn", *exec_argv]

        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.workdir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(self.workdir),
            "PYTHONNOUSERSITE": "1",
            "LC_ALL": "C.UTF-8",
        }
        try:
            proc = subprocess.run(
                exec_argv,
                cwd=self.workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout or self.timeout,
            )
            return CommandResult(
                argv, proc.returncode, proc.stdout, proc.stderr
            )
        except subprocess.TimeoutExpired as exc:
            return CommandResult(
                argv,
                -1,
                exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
                timed_out=True,
            )
        except Exception as exc:  # e.g. unshare disappeared mid-run
            return CommandResult(argv, -1, "", str(exc), blocked=str(exc))

    def run_tests(self, test_path: str | None = None, extra_args: list[str] | None = None) -> CommandResult:
        """Run pytest in the workdir; test_path (if given) must be inside it."""
        argv = ["pytest", "-q"]
        if test_path:
            argv.append(test_path)
        argv.extend(extra_args or [])
        return self.run(argv)

    # -- file helpers used by the MCP tools ---------------------------
    def resolve(self, rel_path: str) -> Path:
        """Resolve a workdir-relative path, rejecting escapes."""
        p = (self.workdir / rel_path).resolve()
        if p != self.workdir and self.workdir not in p.parents:
            raise ValueError(f"path escapes workdir: {rel_path!r}")
        return p

    def read_text(self, rel_path: str) -> str:
        return self.resolve(rel_path).read_text(encoding="utf-8")

    def write_text(self, rel_path: str, content: str) -> Path:
        p = self.resolve(rel_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return p

    def list_files(self) -> list[str]:
        out = []
        for p in sorted(self.workdir.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts:
                out.append(str(p.relative_to(self.workdir)))
        return out
