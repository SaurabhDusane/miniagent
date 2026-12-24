"""Checks on the evaluation tasks themselves. No model is called."""

import json

import pytest

from evals import run_eval
from evals.run_eval import ANSWER_TIMEOUT, run_agent, run_model_alone, summarise, working_folder
from evals.tasks import TASKS, UNITS, collatz_steps, numbers

BY_NAME = {task.name: task for task in TASKS}


def test_names_are_unique_and_expected_values_hold():
    assert len(BY_NAME) == len(TASKS) == 24
    assert collatz_steps(97) == 118
    assert sorted(UNITS.values())[-1] > sorted(UNITS.values())[-2]


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.name)
def test_doing_nothing_fails(task):
    with working_folder(task) as folder:
        assert not task.check("", folder)


def test_a_right_answer_passes_and_a_wrong_one_fails(tmp_path):
    assert BY_NAME["product"].check("That is 447,608,688.", tmp_path)
    assert not BY_NAME["product"].check("That is 447,608,687.", tmp_path)
    (tmp_path / "answer.txt").write_text("56088\n")
    assert BY_NAME["write_product"].check("", tmp_path)
    (tmp_path / "answer.txt").write_text("The answer is 56088")
    assert not BY_NAME["write_product"].check("", tmp_path)


def test_numbers_ignore_thousands_separators():
    assert numbers("$12,500.75 and -3, then 1,234,567") == [12500.75, -3, 1234567]


def test_a_crash_counts_as_a_failed_attempt(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("no server")

    monkeypatch.setattr("miniagent.agent.Agent.run", boom)
    attempt = run_agent(BY_NAME["product"], "any", "local")
    assert not attempt["passed"]
    assert attempt["stop_reason"] == "crash: RuntimeError"
    assert summarise([attempt])["passed"] == 0


@pytest.mark.parametrize("attempt", [run_agent, run_model_alone])
@pytest.mark.parametrize("thinking", [True, False])
def test_thinking_is_switched_off_only_when_asked(monkeypatch, attempt, thinking):
    calls = []

    def create(self, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("no server")

    monkeypatch.setattr("anthropic.resources.messages.Messages.create", create)
    attempt(BY_NAME["product"], "any", "key", thinking=thinking)
    assert [call.get("thinking") for call in calls] == [None if thinking else {"type": "disabled"}]


@pytest.mark.parametrize("attempt", [run_agent, run_model_alone])
def test_a_slow_answer_is_waited_for(monkeypatch, attempt):
    """The client's own limit is ten minutes, and it then asks again."""
    waits = []

    def create(self, **kwargs):
        waits.append(self._client.timeout)
        raise RuntimeError("no server")

    monkeypatch.setattr("anthropic.resources.messages.Messages.create", create)
    attempt(BY_NAME["product"], "any", "key")
    assert waits == [ANSWER_TIMEOUT]


def test_resume_keeps_saved_attempts_and_adds_the_rest(monkeypatch, tmp_path):
    def attempt(task, *args):
        asked.append(task.name)
        result = {"task": task.name, "group": task.group, "passed": True, "stop_reason": "end_turn"}
        return {**result, "seconds": 1.0, "tools": []}

    def evaluate(*extra):
        asked.clear()
        monkeypatch.setattr("sys.argv", ["run_eval", "--model", "m", "--base-url", "http://x", *extra])
        run_eval.main()
        return json.loads((tmp_path / "m.json").read_text())

    asked = []
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path)
    monkeypatch.setattr(run_eval, "run_agent", attempt)
    monkeypatch.setattr(run_eval, "run_model_alone", attempt)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "")
    once = evaluate()
    assert len(asked) == 24 + 8

    del once["agent"][5:]
    (tmp_path / "m.json").write_text(json.dumps(once))
    assert evaluate("--resume")["summary"] == {
        "agent": summarise([{**a, "repeat": 1} for a in once["agent"]] + [attempt(t) for t in TASKS[5:]]),
        "model_alone_on_calculate": once["summary"]["model_alone_on_calculate"],
    }

    twice = evaluate("--resume", "--repeats", "2")
    assert len(asked) == 24 + 8
    assert twice["summary"]["agent"]["attempts"] == 48
    assert twice["run"]["complete"]
