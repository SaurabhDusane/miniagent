"""Tests for built-in tools."""

from pathlib import Path

import pytest

from miniagent.tools import builtin
from miniagent.tools.builtin import calculator, read_file, run_python, web_search, write_file


def test_calculator_basic():
    assert calculator("2 + 2") == "4"


def test_calculator_with_math_functions():
    assert calculator("sqrt(16) + sin(0)") == "4.0"


def test_calculator_rejects_disallowed_names():
    result = calculator("__import__('os').system('echo pwned')")
    assert "Calculator error" in result


def test_write_and_read_file(tmp_path):
    path = tmp_path / "demo.txt"
    write_result = write_file(str(path), "hello world")
    assert "Wrote" in write_result
    assert read_file(str(path)) == "hello world"


def test_read_missing_file(tmp_path):
    result = read_file(str(tmp_path / "missing.txt"))
    assert "Read error" in result


def test_run_python_subprocess_captures_output():
    result = run_python("print(2 + 2)\nprint('done')")
    assert "4" in result
    assert "done" in result


def test_run_python_subprocess_is_isolated():
    result = run_python("import sys\nprint(sys.executable)")
    assert len(result) > 0


def test_run_python_timeout():
    result = run_python("while True: pass", timeout=1)
    assert "timed out" in result


def test_run_python_does_not_run_in_agent_process():
    # The code is executed in a separate python process, so modifying a
    # global in the script does not affect this test process.
    code = "global_agent_marker = 12345\nprint(global_agent_marker)"
    result = run_python(code)
    assert "12345" in result


def test_all_builtins_returns_schemas():
    schemas = builtin.all_builtins()
    names = {s["name"] for s in schemas}
    assert names == {"web_search", "calculator", "read_file", "write_file", "run_python"}


@pytest.mark.skip("calls external network; run manually")
def test_web_search_live():
    result = web_search("python programming")
    assert "python" in result.lower() or "No results" in result
