"""Core ReAct agent loop."""

import json
import time
from typing import Any, Dict, List, Optional, Tuple

from anthropic import Anthropic
from anthropic.types import Message, ToolUseBlock

from miniagent.config import settings
from miniagent.memory import ConversationMemory
from miniagent.tools.registry import ToolError, registry
from miniagent.tracing import Tracer


class AgentLoopError(Exception):
    """Raised when the agent loop detects a loop or iteration cap."""


class Agent:
    """A minimal ReAct agent built directly on the Anthropic Messages API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_iterations: Optional[int] = None,
        token_budget: Optional[int] = None,
        log_path: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or settings.api_key
        self.model = model or settings.model
        self.max_iterations = max_iterations if max_iterations is not None else settings.max_iterations
        self.token_budget = token_budget if token_budget is not None else settings.token_budget
        self.log_path = log_path or settings.log_path
        self.system_prompt = system_prompt or (
            "You are a helpful assistant with access to tools. "
            "Think step by step, call tools when needed, and finally answer the user."
        )
        self.client = Anthropic(api_key=self.api_key)
        self.memory = ConversationMemory(
            token_budget=self.token_budget,
            system_prompt=self.system_prompt,
        )
        self.tracer = Tracer(log_path=self.log_path)
        self._call_history: List[Tuple[str, str]] = []

    def run(self, user_input: str) -> Dict[str, Any]:
        """Run the agent loop until completion or cap."""
        self.memory.add_user(user_input)
        self.tracer.log_step(
            iteration=0,
            role="user",
            content=user_input,
            event="user_input",
        )

        iteration = 0
        response: Optional[Message] = None
        while iteration < self.max_iterations:
            iteration += 1
            messages = self.memory.get_messages()
            start_time = time.time()
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=self.system_prompt,
                messages=messages,
                tools=registry.get_schemas(),
            )
            elapsed = time.time() - start_time

            self._log_model_response(iteration, response, elapsed)
            self.memory.add_assistant(response.content)

            stop_reason = response.stop_reason
            if stop_reason == "tool_use":
                tool_use_blocks = [block for block in response.content if isinstance(block, ToolUseBlock)]
                if self._is_loop(tool_use_blocks):
                    message = "Repeated identical tool calls detected; aborting to avoid a loop."
                    self.tracer.log_step(
                        iteration=iteration,
                        role="system",
                        content=message,
                        event="loop_detected",
                    )
                    return self._finish(
                        answer=message,
                        iterations=iteration,
                        stop_reason="loop_detected",
                    )

                tool_results = self._execute_tools(tool_use_blocks, iteration)
                self.memory.add_tool_results(tool_results)
                continue

            if stop_reason == "end_turn":
                final_text = self._extract_text(response)
                return self._finish(
                    answer=final_text,
                    iterations=iteration,
                    stop_reason="end_turn",
                )

            if stop_reason in ("max_tokens", "stop_sequence"):
                final_text = self._extract_text(response)
                return self._finish(
                    answer=final_text,
                    iterations=iteration,
                    stop_reason=stop_reason,
                )

            return self._finish(
                answer=self._extract_text(response),
                iterations=iteration,
                stop_reason=str(stop_reason),
            )

        cap_message = f"Reached the maximum iteration cap ({self.max_iterations})."
        self.tracer.log_step(
            iteration=iteration,
            role="system",
            content=cap_message,
            event="max_iterations",
        )
        return self._finish(
            answer=cap_message,
            iterations=iteration,
            stop_reason="max_iterations",
        )

    def _execute_tools(
        self,
        tool_use_blocks: List[ToolUseBlock],
        iteration: int,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for block in tool_use_blocks:
            tool_name = block.name
            tool_input = block.input
            tool_id = block.id
            start_time = time.time()
            try:
                output = registry.execute(tool_name, tool_input)
                error = False
            except ToolError as exc:
                output = str(exc)
                error = True
            except Exception as exc:  # noqa: BLE001
                output = f"Unexpected error running '{tool_name}': {exc}"
                error = True
            elapsed = time.time() - start_time

            self.tracer.log_step(
                iteration=iteration,
                role="tool",
                content={
                    "tool_name": tool_name,
                    "tool_input": tool_input,
                    "tool_output": output,
                    "error": error,
                    "duration_ms": round(elapsed * 1000, 2),
                },
                event="tool_execution",
                tool_use_id=tool_id,
            )
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": str(output),
                    "is_error": error,
                }
            )
        return results

    def _is_loop(self, tool_use_blocks: List[ToolUseBlock]) -> bool:
        """Detect repeated identical tool calls across the last two turns."""
        if not tool_use_blocks:
            return False
        current_calls = tuple(
            (block.name, json.dumps(block.input, sort_keys=True))
            for block in tool_use_blocks
        )
        if self._call_history and self._call_history[-1] == current_calls:
            return True
        self._call_history.append(current_calls)
        if len(self._call_history) > 3:
            self._call_history.pop(0)
        return False

    def _extract_text(self, response: Message) -> str:
        return "".join(
            block.text for block in response.content if block.type == "text"
        )

    def _log_model_response(self, iteration: int, response: Message, elapsed: float) -> None:
        reasoning = self._extract_text(response)
        tool_calls = [
            {"name": block.name, "input": block.input}
            for block in response.content
            if isinstance(block, ToolUseBlock)
        ]
        self.tracer.log_step(
            iteration=iteration,
            role="assistant",
            content={
                "reasoning": reasoning,
                "tool_calls": tool_calls,
                "stop_reason": response.stop_reason,
                "duration_ms": round(elapsed * 1000, 2),
            },
            event="model_response",
        )

    def _finish(
        self,
        answer: str,
        iterations: int,
        stop_reason: str,
    ) -> Dict[str, Any]:
        self.tracer.log_step(
            iteration=iterations,
            role="system",
            content={
                "answer": answer,
                "stop_reason": stop_reason,
            },
            event="finish",
        )
        self.tracer.flush()
        return {
            "answer": answer,
            "iterations": iterations,
            "stop_reason": stop_reason,
            "log_path": self.log_path,
        }
