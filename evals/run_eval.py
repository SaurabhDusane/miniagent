"""Run the agent on the tasks in ``tasks.py`` and record how many it completes.

    python -m evals.run_eval --model <model>                      # uses ANTHROPIC_API_KEY
    ollama pull qwen3.5:4b && python -m evals.run_eval --model qwen3.5:4b \
        --base-url http://localhost:11434 --repeats 3             # free, on your machine

Add ``--no-thinking`` for a model that thinks before it answers, when the machine is too slow
for that. It applies to the agent and to the model on its own. ``--resume`` goes on from the
saved attempts after an interrupted run, or adds repeats to a finished one.

Any server that speaks the Anthropic Messages API works. The agent isn't changed for the
evaluation: same loop, same tools, same system prompt. For comparison, the model also gets
the ``calculate`` tasks on its own, in one call without tools.

Writes ``evals/results/<model>.json``, after every attempt. The agent runs code the model writes, so use a
machine where that is acceptable.
"""

import argparse
import contextlib
import functools
import io
import json
import os
import re
import statistics
import tempfile
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

from evals.tasks import TASKS, Task

RESULTS = Path(__file__).resolve().parent / "results"

# Seconds to wait for one answer. The client's own limit is ten minutes, after which it asks
# again: on a slow machine that cuts long answers off and gives them extra tries.
ANSWER_TIMEOUT = 3600


@contextlib.contextmanager
def working_folder(task: Task):
    """An empty folder with the task's files, used as the current directory."""
    before = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="miniagent-eval-") as name:
        folder = Path(name).resolve()
        for file, content in task.files.items():
            (folder / file).parent.mkdir(parents=True, exist_ok=True)
            (folder / file).write_text(content, encoding="utf-8")
        os.chdir(folder)
        try:
            yield folder
        finally:
            os.chdir(before)


def prepared(client: Any, thinking: bool) -> Any:
    """The same client, waiting for slow answers and, if asked, without a thinking phase."""
    client = client.with_options(timeout=ANSWER_TIMEOUT)
    if not thinking:
        client.messages.create = functools.partial(client.messages.create, thinking={"type": "disabled"})
    return client


def run_agent(task: Task, model: str, api_key: str, thinking: bool = True) -> Dict[str, Any]:
    """One attempt with the full agent."""
    from miniagent.agent import Agent

    with working_folder(task) as folder, tempfile.TemporaryDirectory() as logs:
        trace = Path(logs) / "trace.jsonl"
        started = time.time()
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                agent = Agent(api_key=api_key, model=model, log_path=str(trace))
                agent.client = prepared(agent.client, thinking)
                outcome = agent.run(task.prompt)
        except Exception as exc:  # noqa: BLE001 - a crash is a failed attempt, not a crashed run
            outcome = {"answer": "", "iterations": 0, "stop_reason": f"crash: {type(exc).__name__}"}
        seconds = time.time() - started
        steps = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
        tools = [s["content"]["tool_name"] for s in steps if s.get("event") == "tool_execution"]
        return {
            "task": task.name,
            "group": task.group,
            "passed": bool(task.check(outcome["answer"], folder)),
            "stop_reason": outcome["stop_reason"],
            "model_calls": outcome["iterations"],
            "tools": tools,
            "seconds": round(seconds, 1),
            "answer": outcome["answer"][-600:],
        }


def run_model_alone(task: Task, model: str, api_key: str, thinking: bool = True) -> Dict[str, Any]:
    """One attempt in a single call, without tools."""
    from anthropic import Anthropic

    started = time.time()
    try:
        client = prepared(Anthropic(api_key=api_key), thinking)
        reply = client.messages.create(
            model=model, max_tokens=4096, messages=[{"role": "user", "content": task.prompt}]
        )
        answer = "".join(b.text for b in reply.content if b.type == "text")
        stop = str(reply.stop_reason)
    except Exception as exc:  # noqa: BLE001
        answer, stop = "", f"crash: {type(exc).__name__}"
    return {
        "task": task.name,
        "group": task.group,
        "passed": bool(task.check(answer, Path("."))),
        "stop_reason": stop,
        "seconds": round(time.time() - started, 1),
        "answer": answer[-600:],
    }


def summarise(attempts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Totals over attempts, and per group."""
    groups: Dict[str, List[bool]] = {}
    for attempt in attempts:
        groups.setdefault(attempt["group"], []).append(attempt["passed"])
    by_task: Dict[str, List[bool]] = {}
    for attempt in attempts:
        by_task.setdefault(attempt["task"], []).append(attempt["passed"])
    return {
        "passed": sum(a["passed"] for a in attempts),
        "attempts": len(attempts),
        "tasks_passed_every_time": sum(all(v) for v in by_task.values()),
        "tasks": len(by_task),
        "by_group": {g: f"{sum(v)}/{len(v)}" for g, v in groups.items()},
        "stop_reasons": dict(Counter(a["stop_reason"] for a in attempts)),
        "median_seconds": round(statistics.median(a["seconds"] for a in attempts), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate miniagent on checkable tasks")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", help="a server that speaks the Anthropic Messages API")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--only", nargs="+", help="task names")
    parser.add_argument("--no-thinking", action="store_true", help="answer without a thinking phase")
    parser.add_argument("--resume", action="store_true", help="keep the saved attempts and add the rest")
    parser.add_argument("--note", default="", help="what it ran on, saved with the results")
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if args.base_url:  # a local server: never send it a real key
        os.environ["ANTHROPIC_BASE_URL"] = args.base_url
        os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
        api_key = "local"
    if not api_key:
        parser.error("set ANTHROPIC_API_KEY, or pass --base-url for a local server")

    tasks = [t for t in TASKS if not args.only or t.name in args.only]
    agent: List[Dict[str, Any]] = []
    alone: List[Dict[str, Any]] = []
    thinking = not args.no_thinking
    run = {
        "model": args.model,
        "date": str(date.today()),
        "repeats": args.repeats,
        "thinking": thinking,
        "note": args.note,
    }
    path = RESULTS / (re.sub(r"[^A-Za-z0-9.-]+", "-", args.model) + ".json")

    if args.resume and not args.only and path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["run"]["thinking"] != thinking:
            parser.error("the saved attempts used a different thinking setting")
        agent, alone = saved["agent"], saved["model_alone"]
        run["date"] = saved["run"]["date"]

    def save(complete: bool) -> Dict[str, Any]:
        summary = {"agent": summarise(agent)}
        if alone:
            summary["model_alone_on_calculate"] = summarise(alone)
        if not args.only:
            RESULTS.mkdir(parents=True, exist_ok=True)
            result = {
                "run": {**run, "complete": complete},
                "summary": summary,
                "agent": agent,
                "model_alone": alone,
            }
            path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return summary

    for repeat in range(1, args.repeats + 1):
        for task in tasks:
            key = (repeat, task.name)
            if key not in {(a["repeat"], a["task"]) for a in agent}:
                attempt = {"repeat": repeat, **run_agent(task, args.model, api_key, thinking)}
                agent.append(attempt)
                line = f"{repeat} agent {task.name}: {'pass' if attempt['passed'] else 'FAIL'}"
                print(f"{line} {attempt['stop_reason']} {attempt['seconds']}s {attempt['tools']}", flush=True)
            if task.group == "calculate" and key not in {(a["repeat"], a["task"]) for a in alone}:
                attempt = {"repeat": repeat, **run_model_alone(task, args.model, api_key, thinking)}
                alone.append(attempt)
                line = f"{repeat} alone {task.name}: {'pass' if attempt['passed'] else 'FAIL'}"
                print(f"{line} {attempt['stop_reason']} {attempt['seconds']}s", flush=True)
            save(complete=False)

    print(json.dumps(save(complete=True), indent=2))
    if not args.only:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
