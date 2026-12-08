"""Sandbox safety tests: whitelist, confinement, timeout."""

import time

from app.sandbox import Sandbox


def test_whitelist_blocks_arbitrary_commands(tmp_path):
    sb = Sandbox(tmp_path)
    for bad in (["curl", "https://example.com"], ["rm", "-rf", "/"], ["ls"]):
        res = sb.run(bad)
        assert res.blocked is not None, bad
        assert res.returncode == -1


def test_python_runs_inside_workdir(tmp_path):
    sb = Sandbox(tmp_path)
    sb.write_text("hello.py", "print('hi from sandbox')\n")
    res = sb.run(["python", "hello.py"])
    assert res.ok, res.combined
    assert "hi from sandbox" in res.stdout


def test_path_traversal_blocked(tmp_path):
    sb = Sandbox(tmp_path)
    res = sb.run(["python", "../outside.py"])
    assert res.blocked is not None
    try:
        sb.write_text("../escape.py", "x")
    except ValueError:
        pass
    else:
        raise AssertionError("write_text must reject '..'")


def test_timeout_fuse(tmp_path):
    sb = Sandbox(tmp_path, timeout=2)
    sb.write_text("slow.py", "import time; time.sleep(30)\n")
    t0 = time.time()
    res = sb.run(["python", "slow.py"])
    assert res.timed_out
    assert time.time() - t0 < 10


def test_run_tests(tmp_path):
    sb = Sandbox(tmp_path)
    sb.write_text("calc.py", "def add(a, b):\n    return a + b\n")
    sb.write_text(
        "test_calc.py", "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )
    res = sb.run_tests()
    assert res.ok, res.combined
    assert "1 passed" in res.stdout
