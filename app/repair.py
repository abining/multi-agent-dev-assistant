"""Deterministic code-editing engine used by the Mock LLM.

This is the part that makes the mock mode *real* instead of fake logs:
given a task description, the workdir files and the pytest output, it
actually edits code and runs the tests to check its own work.

Three strategies, dispatched from visible evidence only (task text,
test files, failure output) -- never from hidden answers:

1. **Mutation repair** (fix bugs): localise the suspicious function from
   the failing test, enumerate single-token mutations of its AST
   (operator swaps, comparison swaps, and/or swaps, constant tweaks,
   min/max swaps, sorted reverse toggle), apply each one, run pytest,
   keep the first mutation that makes all tests pass. This is the same
   generate-and-validate idea as classic automated program repair.
2. **Feature synthesis** (add a function / endpoint): when pytest fails
   with ``cannot import name 'X'`` / ``has no attribute 'X'``, look X up
   in a small local registry of canonical small-function implementations
   (or synthesise a FastAPI route from the TestClient assertions in the
   test file), append it to the module, run the tests.
3. **Test generation** (write tests): parse ``name(args) == value``
   examples out of the task description and emit a pytest file.

Everything the engine cannot do fails honestly with an explanation;
it never pretends to have edited code it did not touch.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .sandbox import Sandbox

MAX_MUTATION_ATTEMPTS = 60
TEST_TIMEOUT = 15


@dataclass
class RepairResult:
    category: str  # fix | feature | endpoint | tests | noop | failed
    explanation: str
    edits: list[dict[str, str]] = field(default_factory=list)  # {path, summary}
    test_passed: bool | None = None
    test_output: str = ""
    attempts: int = 0


# ---------------------------------------------------------------------------
# small-function registry: canonical implementations for feature synthesis.
# Keyed by function name; the signature is checked against the call sites
# found in the test file before synthesising.
# ---------------------------------------------------------------------------
FEATURE_REGISTRY: dict[str, tuple[list[str], str]] = {
    "clamp": (
        ["x", "lo", "hi"],
        "def clamp(x, lo, hi):\n"
        '    """Return x clamped into [lo, hi]."""\n'
        "    return max(lo, min(hi, x))\n",
    ),
    "is_prime": (
        ["n"],
        "def is_prime(n):\n"
        '    """Return True if n is a prime number."""\n'
        "    if n < 2:\n"
        "        return False\n"
        "    i = 2\n"
        "    while i * i <= n:\n"
        "        if n % i == 0:\n"
        "            return False\n"
        "        i += 1\n"
        "    return True\n",
    ),
    "gcd": (
        ["a", "b"],
        "def gcd(a, b):\n"
        '    """Greatest common divisor (Euclid)."""\n'
        "    while b:\n"
        "        a, b = b, a % b\n"
        "    return abs(a)\n",
    ),
    "fibonacci": (
        ["n"],
        "def fibonacci(n):\n"
        '    """Return the n-th Fibonacci number (0-indexed)."""\n'
        "    a, b = 0, 1\n"
        "    for _ in range(n):\n"
        "        a, b = b, a + b\n"
        "    return a\n",
    ),
    "factorial": (
        ["n"],
        "def factorial(n):\n"
        '    """Return n!."""\n'
        "    result = 1\n"
        "    for i in range(2, n + 1):\n"
        "        result *= i\n"
        "    return result\n",
    ),
    "reverse_string": (
        ["s"],
        "def reverse_string(s):\n"
        '    """Return s reversed."""\n'
        "    return s[::-1]\n",
    ),
    "is_palindrome": (
        ["s"],
        "def is_palindrome(s):\n"
        '    """Return True if s reads the same forwards and backwards."""\n'
        "    return s == s[::-1]\n",
    ),
    "celsius_to_fahrenheit": (
        ["c"],
        "def celsius_to_fahrenheit(c):\n"
        '    """Convert Celsius to Fahrenheit."""\n'
        "    return c * 9 / 5 + 32\n",
    ),
    "count_words": (
        ["text"],
        "def count_words(text):\n"
        '    """Return the number of whitespace-separated words in text."""\n'
        "    return len(text.split())\n",
    ),
    "flatten": (
        ["lst"],
        "def flatten(lst):\n"
        '    """Recursively flatten a nested list."""\n'
        "    out = []\n"
        "    for item in lst:\n"
        "        if isinstance(item, list):\n"
        "            out.extend(flatten(item))\n"
        "        else:\n"
        "            out.append(item)\n"
        "    return out\n",
    ),
}


def _simplify_line(line: str) -> str:
    """Drop arithmetic-identity artifacts a mutation may leave behind.

    E.g. ``len(s) * 1`` -> ``len(s)`` or ``len(s) - 0`` -> ``len(s)``.
    Only applied when the full suite still passes afterwards.
    """
    for pat in (" - 0", " + 0", " * 1", " / 1"):
        if pat in line:
            return line.replace(pat, "", 1)
    return line


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _run_pytest(sb: Sandbox, path: str | None = None, emit=None) -> tuple[bool, str]:
    res = sb.run_tests(path)
    output = (res.stdout + "\n" + res.stderr).strip()
    if res.timed_out:
        output += "\n[TIMEOUT]"
    if emit:
        emit("tool_call", {"tool": "run_tests", "args": {"path": path}, "returncode": res.returncode})
    # exit code 5 == no tests collected
    return res.returncode == 0, output


def _py_files(workdir: Path) -> list[Path]:
    return sorted(
        p for p in workdir.glob("*.py")
        if "__pycache__" not in p.parts
    )


def _test_files(workdir: Path) -> list[Path]:
    return [p for p in _py_files(workdir) if p.name.startswith("test_")]


def _module_files(workdir: Path) -> list[Path]:
    return [p for p in _py_files(workdir) if not p.name.startswith("test_")]


def _parse(source: str) -> ast.Module | None:
    try:
        return ast.parse(source)
    except SyntaxError:
        return None


# ---------------------------------------------------------------------------
# mutation repair
# ---------------------------------------------------------------------------
_ARITH_OPS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*",
    ast.Div: "/", ast.FloorDiv: "//", ast.Mod: "%",
}
_CMP_OPS = {
    ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">",
    ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
}


def _splice(source: str, lineno: int, col_start: int, col_end: int, replacement: str) -> str:
    lines = source.split("\n")
    line = lines[lineno - 1]
    lines[lineno - 1] = line[:col_start] + replacement + line[col_end:]
    return "\n".join(lines)


def _mutations_for_function(source: str, func: ast.FunctionDef):
    """Yield (description, new_source) single-token mutations."""
    seen: set[str] = set()

    def emit(desc: str, new_source: str):
        if new_source != source and new_source not in seen:
            seen.add(new_source)
            yield desc, new_source

    for node in ast.walk(func):
        # arithmetic operator swap: locate the operator token after the left operand
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH_OPS:
            left_end = node.left.end_col_offset
            line = source.split("\n")[node.lineno - 1]
            i = left_end
            while i < len(line) and line[i] == " ":
                i += 1
            cur = _ARITH_OPS[type(node.op)]
            width = 2 if cur == "//" else 1
            for op_cls, op_text in _ARITH_OPS.items():
                if op_text == cur:
                    continue
                yield from emit(
                    f"{func.name}: {cur} -> {op_text} (line {node.lineno})",
                    _splice(source, node.lineno, i, i + width, op_text),
                )
        # comparison swap
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP_OPS:
            left_end = node.left.end_col_offset
            line = source.split("\n")[node.lineno - 1]
            i = left_end
            while i < len(line) and line[i] == " ":
                i += 1
            cur = _CMP_OPS[type(node.ops[0])]
            width = 2 if cur in ("<=", ">=", "==", "!=") else 1
            for op_cls, op_text in _CMP_OPS.items():
                if op_text == cur:
                    continue
                yield from emit(
                    f"{func.name}: {cur} -> {op_text} (line {node.lineno})",
                    _splice(source, node.lineno, i, i + width, op_text),
                )
            # negate the whole comparison
            yield from emit(
                f"{func.name}: negate comparison (line {node.lineno})",
                _negate_compare(source, node),
            )
        # and <-> or
        elif isinstance(node, ast.BoolOp):
            line = source.split("\n")[node.lineno - 1]
            first_end = node.values[0].end_col_offset
            i = first_end
            while i < len(line) and line[i] == " ":
                i += 1
            cur = "and" if isinstance(node.op, ast.And) else "or"
            other = "or" if cur == "and" else "and"
            if line[i:i + len(cur)] == cur:
                yield from emit(
                    f"{func.name}: {cur} -> {other} (line {node.lineno})",
                    _splice(source, node.lineno, i, i + len(cur), other),
                )
        # integer constant tweak: n -> n+1 / n-1 (covers off-by-one)
        elif isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            for new_val in (node.value + 1, node.value - 1):
                if new_val < 0:
                    continue
                yield from emit(
                    f"{func.name}: constant {node.value} -> {new_val} (line {node.lineno})",
                    _splice(source, node.lineno, node.col_offset, node.end_col_offset, str(new_val)),
                )
        # min <-> max
        elif isinstance(node, ast.Name) and node.id in ("min", "max"):
            other = "max" if node.id == "min" else "min"
            yield from emit(
                f"{func.name}: {node.id} -> {other} (line {node.lineno})",
                _splice(source, node.lineno, node.col_offset, node.end_col_offset, other),
            )
        # sorted(...) reverse toggle
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sorted":
            has_reverse = any(kw.arg == "reverse" for kw in node.keywords)
            if has_reverse:
                continue
            yield from emit(
                f"{func.name}: sorted(...) -> sorted(..., reverse=True) (line {node.lineno})",
                _splice(source, node.lineno, node.end_col_offset - 1, node.end_col_offset - 1, ", reverse=True"),
            )


def _negate_compare(source: str, node: ast.Compare) -> str:
    lines = source.split("\n")
    if node.lineno != node.end_lineno:
        return source  # multi-line comparison: skip
    line = lines[node.lineno - 1]
    new_line = (
        line[:node.col_offset] + "not (" + line[node.col_offset:node.end_col_offset]
        + ")" + line[node.end_col_offset:]
    )
    lines[node.lineno - 1] = new_line
    return "\n".join(lines)


def _localise_target(workdir: Path, test_output: str) -> list[str]:
    """Guess the buggy function name(s) from test names and tracebacks."""
    names: list[str] = []
    for m in re.finditer(r"test_(\w+)", test_output):
        cand = m.group(1)
        if cand not in names:
            names.append(cand)
    # traceback frames: "file.py:12: in funcname"
    for m in re.finditer(r"\.py:\d+: in (\w+)", test_output):
        cand = m.group(1)
        if cand not in names and cand != "<module>":
            names.append(cand)
    # test bodies: calls to names defined in the modules under test
    defined = set()
    for mod in _module_files(workdir):
        tree = _parse(mod.read_text(encoding="utf-8"))
        if tree:
            defined |= {
                n.name for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            }
    for tf in _test_files(workdir):
        tree = _parse(tf.read_text(encoding="utf-8"))
        if not tree:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in defined and node.func.id not in names:
                    names.append(node.func.id)
    return names


# ---------------------------------------------------------------------------
# feature / endpoint synthesis
# ---------------------------------------------------------------------------
_MISSING_RE = re.compile(
    r"(?:cannot import name|has no attribute|name) '(\w+)' (?:from|is not defined)?"
)


def _missing_symbol(test_output: str) -> str | None:
    m = _MISSING_RE.search(test_output)
    return m.group(1) if m else None


def _call_arg_count(test_source: str, name: str) -> int | None:
    tree = _parse(test_source)
    if not tree:
        return None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == name
        ):
            return len(node.args)
    return None


def _synthesise_endpoint(test_source: str) -> dict[str, Any] | None:
    """Build a FastAPI route from TestClient assertions in the test file."""
    tree = _parse(test_source)
    if tree is None or "TestClient" not in test_source:
        return None
    method, path = None, None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "post", "put", "delete")
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            method, path = node.func.attr, node.args[0].value
            break
    if not method or not path or "{" in path:
        return None
    expected: Any = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Call)
            and isinstance(node.left.func, ast.Attribute)
            and node.left.func.attr == "json"
            and node.comparators
            and isinstance(node.comparators[0], ast.Dict)
        ):
            try:
                expected = ast.literal_eval(node.comparators[0])
            except Exception:
                return None
            break
    func_name = path.strip("/").replace("/", "_").replace("-", "_") or "root"
    func_name = re.sub(r"\W", "_", func_name)
    body = repr(expected) if isinstance(expected, dict) else "{}"
    code = (
        f'\n@app.{method}("{path}")\n'
        f"def {func_name}():\n"
        f"    return {body}\n"
    )
    # module that defines `app`: `from service import app`
    module = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(
            a.name == "app" for a in node.names
        ):
            module = node.module
            break
    if not module:
        return None
    return {"module": module, "code": code, "summary": f"add {method.upper()} {path}"}


# ---------------------------------------------------------------------------
# test generation
# ---------------------------------------------------------------------------
_EXAMPLE_RE = re.compile(r"^\s*-\s+(.+)$", re.MULTILINE)


def _extract_examples(description: str) -> list[str]:
    examples = []
    in_block = False
    for line in description.splitlines():
        if line.strip().lower().startswith("example"):
            in_block = True
            continue
        if in_block:
            m = _EXAMPLE_RE.match(line)
            if m:
                examples.append(m.group(1).strip())
            elif line.strip() == "":
                continue
            elif examples:
                break
    return examples


_CMP_RE = re.compile(r"(==|!=| is | is not | in |>=|<=|>|<)")


def _generate_tests(description: str, module_names: list[str]) -> str:
    examples = _extract_examples(description)
    lines = [
        '"""Tests generated by the Coder agent from the examples in the task."""',
        "",
    ]
    for mod in module_names:
        lines.append(f"from {mod} import *")
    lines.append("")
    for i, ex in enumerate(examples, 1):
        segments = [s.strip() for s in ex.split(";") if s.strip()]
        lines.append(f"def test_case_{i}():")
        if not segments:
            lines.append("    assert True  # empty example")
            continue
        for j, seg in enumerate(segments):
            last = j == len(segments) - 1
            if last and _CMP_RE.search(seg):
                lines.append(f"    assert {seg}")
            else:
                lines.append(f"    {seg}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------
class RepairEngine:
    """Runs the deterministic edit loop inside a task workdir."""

    def __init__(self, sandbox: Sandbox, task_id: str, emit: Callable | None = None):
        self.sb = sandbox
        self.workdir = sandbox.workdir
        self.task_id = task_id
        self.emit = emit or (lambda *a, **k: None)

    def _emit_tool(self, tool: str, args: dict, extra: dict | None = None):
        self.emit("tool_call", {"tool": tool, "args": args, **(extra or {})})

    def run(self, description: str) -> RepairResult:
        test_files = _test_files(self.workdir)
        modules = _module_files(self.workdir)

        # No tests at all -> the task is to write tests.
        if not test_files:
            return self._write_tests(description, modules)

        passed, output = _run_pytest(self.sb, emit=self.emit)
        if passed:
            return RepairResult(
                category="noop",
                explanation="Tests already pass; no code change needed.",
                test_passed=True,
                test_output=output,
            )

        # 1) missing symbol -> feature synthesis
        missing = _missing_symbol(output)
        if missing:
            result = self._add_feature(missing, output)
            if result is not None:
                return result

        # 2) TestClient 404-style failure -> endpoint synthesis
        for tf in test_files:
            ep = _synthesise_endpoint(tf.read_text(encoding="utf-8"))
            if ep:
                result = self._add_endpoint(ep)
                if result is not None:
                    return result

        # 3) mutation repair
        return self._repair_by_mutation(description, output)

    # -- strategy: write tests -------------------------------------------
    def _write_tests(self, description: str, modules: list[Path]) -> RepairResult:
        mod_names = [m.stem for m in modules]
        content = _generate_tests(description, mod_names)
        if "def test_case_" not in content:
            return RepairResult(
                category="failed",
                explanation="Could not parse any examples from the task description.",
                test_passed=False,
            )
        self.sb.write_text("test_generated.py", content)
        self._emit_tool("write_file", {"path": "test_generated.py"})
        passed, output = _run_pytest(self.sb, "test_generated.py", emit=self.emit)
        n_tests = content.count("def test_case_")
        return RepairResult(
            category="tests",
            explanation=f"Generated test_generated.py with {n_tests} test(s) from the task examples.",
            edits=[{"path": "test_generated.py", "summary": f"{n_tests} generated tests"}],
            test_passed=passed,
            test_output=output,
        )

    # -- strategy: feature synthesis --------------------------------------
    def _add_feature(self, name: str, first_output: str) -> RepairResult | None:
        if name not in FEATURE_REGISTRY:
            return RepairResult(
                category="failed",
                explanation=(
                    f"Tests need a missing symbol {name!r}, but the mock registry "
                    "has no canonical implementation for it."
                ),
                test_passed=False,
                test_output=first_output,
            )
        params, code = FEATURE_REGISTRY[name]
        # find the module the test imports it from
        target: Path | None = None
        for tf in _test_files(self.workdir):
            src = tf.read_text(encoding="utf-8")
            tree = _parse(src)
            if not tree:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and any(
                    a.name == name for a in node.names
                ):
                    target = self.workdir / f"{node.module}.py"
                    # check the call-site arity matches the registry signature
                    n_args = _call_arg_count(src, name)
                    if n_args is not None and n_args != len(params):
                        return RepairResult(
                            category="failed",
                            explanation=(
                                f"Registry {name} takes {len(params)} args but "
                                f"tests call it with {n_args}."
                            ),
                            test_passed=False,
                            test_output=first_output,
                        )
        if target is None or not target.exists():
            mods = _module_files(self.workdir)
            target = mods[0] if mods else None
        if target is None:
            return RepairResult(
                category="failed",
                explanation=f"No module file found to add {name!r} to.",
                test_passed=False,
                test_output=first_output,
            )
        original = target.read_text(encoding="utf-8")
        target.write_text(original.rstrip("\n") + "\n\n" + code, encoding="utf-8")
        self._emit_tool("write_file", {"path": target.name})
        passed, output = _run_pytest(self.sb, emit=self.emit)
        if passed:
            return RepairResult(
                category="feature",
                explanation=f"Added {name}({', '.join(params)}) to {target.name} from the local registry.",
                edits=[{"path": target.name, "summary": f"add function {name}"}],
                test_passed=True,
                test_output=output,
            )
        target.write_text(original, encoding="utf-8")
        return RepairResult(
            category="failed",
            explanation=f"Synthesised {name} but the tests still fail.",
            test_passed=False,
            test_output=output,
        )

    # -- strategy: endpoint synthesis --------------------------------------
    def _add_endpoint(self, ep: dict[str, Any]) -> RepairResult | None:
        target = self.workdir / f"{ep['module']}.py"
        if not target.exists():
            return None
        original = target.read_text(encoding="utf-8")
        if ep["code"].strip().splitlines()[0] in original:
            return None
        target.write_text(original.rstrip("\n") + "\n" + ep["code"], encoding="utf-8")
        self._emit_tool("write_file", {"path": target.name})
        passed, output = _run_pytest(self.sb, emit=self.emit)
        if passed:
            return RepairResult(
                category="endpoint",
                explanation=f"Added FastAPI route: {ep['summary']}.",
                edits=[{"path": target.name, "summary": ep["summary"]}],
                test_passed=True,
                test_output=output,
            )
        target.write_text(original, encoding="utf-8")
        return None  # fall through to mutation repair

    # -- strategy: mutation repair -----------------------------------------
    def _repair_by_mutation(self, description: str, first_output: str) -> RepairResult:
        targets = _localise_target(self.workdir, first_output)
        modules = _module_files(self.workdir)
        attempts = 0
        tried: set[str] = set()

        # order: localised functions first, then every top-level function
        funcs: list[tuple[Path, ast.FunctionDef]] = []
        for mod in modules:
            src = mod.read_text(encoding="utf-8")
            tree = _parse(src)
            if not tree:
                continue
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    funcs.append((mod, node))
        funcs.sort(key=lambda fn: 0 if fn[1].name in targets else 1)

        failing_file = None
        m = re.search(r"FAILED (\S+?\.py)", first_output)
        if m:
            failing_file = m.group(1)

        for mod, func in funcs:
            src = mod.read_text(encoding="utf-8")
            for desc, candidate in _mutations_for_function(src, func):
                if attempts >= MAX_MUTATION_ATTEMPTS:
                    return RepairResult(
                        category="failed",
                        explanation=(
                            f"Tried {attempts} single-token mutations without "
                            "a passing run; giving up."
                        ),
                        test_passed=False,
                        test_output=first_output,
                        attempts=attempts,
                    )
                if candidate in tried:
                    continue
                tried.add(candidate)
                attempts += 1
                mod.write_text(candidate, encoding="utf-8")
                passed, output = _run_pytest(
                    self.sb, failing_file, emit=self.emit
                )
                if passed:
                    # confirm with the full suite before accepting
                    full_passed, full_output = _run_pytest(self.sb, emit=self.emit)
                    if full_passed:
                        explanation = f"Fixed {mod.name}::{func.name} by mutation: {desc}."
                        # try to clean up identity artifacts on the mutated line
                        m_line = re.search(r"\(line (\d+)\)", desc)
                        if m_line:
                            lineno = int(m_line.group(1))
                            lines = candidate.split("\n")
                            cleaned = _simplify_line(lines[lineno - 1])
                            if cleaned != lines[lineno - 1]:
                                lines[lineno - 1] = cleaned
                                simplified = "\n".join(lines)
                                mod.write_text(simplified, encoding="utf-8")
                                s_passed, s_output = _run_pytest(self.sb, emit=self.emit)
                                if s_passed:
                                    return RepairResult(
                                        category="fix",
                                        explanation=explanation + " (cleaned up identity artifact)",
                                        edits=[{"path": mod.name, "summary": desc}],
                                        test_passed=True,
                                        test_output=s_output,
                                        attempts=attempts,
                                    )
                                mod.write_text(candidate, encoding="utf-8")
                        return RepairResult(
                            category="fix",
                            explanation=explanation,
                            edits=[{"path": mod.name, "summary": desc}],
                            test_passed=True,
                            test_output=full_output,
                            attempts=attempts,
                        )
                    mod.write_text(src, encoding="utf-8")
                else:
                    mod.write_text(src, encoding="utf-8")
        return RepairResult(
            category="failed",
            explanation=(
                f"No single-token mutation in {targets or 'the modules'} fixed "
                "the failing tests."
            ),
            test_passed=False,
            test_output=first_output,
            attempts=attempts,
        )
