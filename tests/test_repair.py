"""Repair engine tests: the mock LLM really edits code and runs tests."""

from app.repair import RepairEngine
from app.sandbox import Sandbox


def _engine(tmp_path):
    return RepairEngine(Sandbox(tmp_path), "test-task")


def test_mutation_repair_fixes_wrong_operator(tmp_path):
    sb = Sandbox(tmp_path)
    sb.write_text("calc.py", "def add(a, b):\n    return a - b\n")
    sb.write_text(
        "test_calc.py",
        "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    )
    result = _engine(tmp_path).run("Fix add(a, b) which returns a - b instead of a + b.")
    assert result.category == "fix", result.explanation
    assert result.test_passed is True
    assert "return a + b" in sb.read_text("calc.py")


def test_feature_synthesis_adds_clamp(tmp_path):
    sb = Sandbox(tmp_path)
    sb.write_text("calc.py", "def add(a, b):\n    return a + b\n")
    sb.write_text(
        "test_calc.py",
        "from calc import clamp\n\n\ndef test_clamp():\n    assert clamp(15, 0, 10) == 10\n",
    )
    result = _engine(tmp_path).run("Add clamp(x, lo, hi) to calc.py.")
    assert result.category == "feature", result.explanation
    assert result.test_passed is True
    assert "def clamp" in sb.read_text("calc.py")


def test_test_generation_from_examples(tmp_path):
    sb = Sandbox(tmp_path)
    sb.write_text("calc.py", "def add(a, b):\n    return a + b\n")
    desc = (
        "Write tests for calc.py, save to test_generated.py.\n"
        "Examples:\n- add(2, 3) == 5\n- add(-1, 1) == 0\n"
    )
    result = _engine(tmp_path).run(desc)
    assert result.category == "tests", result.explanation
    assert result.test_passed is True
    assert "def test_case_1" in sb.read_text("test_generated.py")


def test_unfixable_bug_fails_honestly(tmp_path):
    sb = Sandbox(tmp_path)
    # No single-token mutation can fix this: the function is entirely wrong.
    sb.write_text("calc.py", "def add(a, b):\n    return 42\n")
    sb.write_text(
        "test_calc.py",
        "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    )
    result = _engine(tmp_path).run("Fix add(a, b).")
    assert result.category == "failed"
    assert result.test_passed is False
