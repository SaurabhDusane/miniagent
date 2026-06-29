"""Structured step / tool trace logging."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class Tracer:
    """Logs every agent iteration to console and a JSONL file."""

    def __init__(self, log_path: Optional[str] = None) -> None:
        self.log_path = Path(log_path) if log_path else None
        self._buffer: List[Dict[str, Any]] = []

    def log_step(self, iteration: int, role: str, content: Any, **kwargs: Any) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "iteration": iteration,
            "role": role,
            "content": content,
            **kwargs,
        }
        self._buffer.append(record)
        self._console_print(record)

    def flush(self) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            for record in self._buffer:
                fh.write(json.dumps(record, default=str) + "\n")
        self._buffer.clear()

    def _console_print(self, record: Dict[str, Any]) -> None:
        iteration = record.get("iteration", 0)
        role = record.get("role", "")
        event = record.get("event", "")
        timestamp = record.get("timestamp", "")
        short_ts = timestamp.split("T")[1][:8] if "T" in timestamp else timestamp

        if role == "assistant" and event == "model_response":
            content = record.get("content", {})
            reasoning = content.get("reasoning", "")
            tool_calls = content.get("tool_calls", [])
            stop_reason = content.get("stop_reason", "")
            duration = content.get("duration_ms", 0)
            print(f"\n[{short_ts}] Iteration {iteration} | assistant ({duration}ms)", file=sys.stderr)
            if reasoning:
                print(f"  Reasoning: {reasoning.strip()}", file=sys.stderr)
            if tool_calls:
                for call in tool_calls:
                    print(f"  Tool: {call['name']}({json.dumps(call['input'], ensure_ascii=False)})", file=sys.stderr)
            print(f"  Stop reason: {stop_reason}", file=sys.stderr)
        elif role == "tool" and event == "tool_execution":
            content = record.get("content", {})
            print(
                f"\n[{short_ts}] Iteration {iteration} | tool {content.get('tool_name')} "
                f"({content.get('duration_ms', 0)}ms) error={content.get('error', False)}",
                file=sys.stderr,
            )
            print(f"  Input: {json.dumps(content.get('tool_input', {}), ensure_ascii=False)}", file=sys.stderr)
            print(f"  Output: {content.get('tool_output', '')}", file=sys.stderr)
        elif role == "user" and event == "user_input":
            print(f"\n[{short_ts}] Iteration {iteration} | user: {record.get('content', '')}", file=sys.stderr)
        elif event == "finish":
            content = record.get("content", {})
            print(
                f"\n[{short_ts}] Iteration {iteration} | finish ({content.get('stop_reason')})",
                file=sys.stderr,
            )
            print(f"  Answer: {content.get('answer', '')}", file=sys.stderr)
        elif event in ("loop_detected", "max_iterations"):
            print(f"\n[{short_ts}] Iteration {iteration} | {event}: {record.get('content', '')}", file=sys.stderr)
        else:
            print(f"\n[{short_ts}] Iteration {iteration} | {role}/{event}: {record.get('content', '')}", file=sys.stderr)
