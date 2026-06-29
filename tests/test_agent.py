"""Tests for the ReAct agent loop."""

from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from anthropic.types import TextBlock, ToolUseBlock

from miniagent.agent import Agent
from miniagent.tools import registry


class FakeMessage:
    """Minimal stand-in for Anthropic's Message response."""

    def __init__(self, content: List[Any], stop_reason: str):
        self.content = content
        self.stop_reason = stop_reason
        self.role = "assistant"
        self.model = "fake-model"


@pytest.fixture(autouse=True)
def register_echo_tool():
    """Register a simple tool for agent tests and restore the original registry after."""
    original_tools = dict(registry._tools)
    original_schemas = dict(registry._schemas)
    registry._tools.clear()
    registry._schemas.clear()

    @registry.register
    def echo(message: str) -> str:
        """Echo a message back."""
        return f"echo: {message}"

    yield
    registry._tools.clear()
    registry._schemas.clear()
    registry._tools.update(original_tools)
    registry._schemas.update(original_schemas)


@pytest.fixture
def agent():
    return Agent(
        api_key="test-key",
        model="test-model",
        max_iterations=5,
        token_budget=10000,
        log_path=None,
    )


def test_agent_returns_direct_text_answer(agent):
    agent.client.messages.create = MagicMock(
        return_value=FakeMessage(
            [TextBlock(text="The answer is 42.", type="text")],
            stop_reason="end_turn",
        )
    )
    result = agent.run("What is the answer?")
    assert result["answer"] == "The answer is 42."
    assert result["stop_reason"] == "end_turn"
    assert result["iterations"] == 1


def test_agent_executes_tool_and_returns_answer(agent):
    calls = [
        FakeMessage(
            [ToolUseBlock(id="tu1", name="echo", input={"message": "hi"}, type="tool_use")],
            stop_reason="tool_use",
        ),
        FakeMessage(
            [TextBlock(text="The tool said echo: hi", type="text")],
            stop_reason="end_turn",
        ),
    ]
    agent.client.messages.create = MagicMock(side_effect=calls)

    result = agent.run("Say hi")
    assert result["answer"] == "The tool said echo: hi"
    assert result["iterations"] == 2
    assert result["stop_reason"] == "end_turn"

    # Verify the tool result was passed back to the model.
    messages = agent.memory.get_messages()
    assert len(messages) == 4
    assert messages[1]["role"] == "assistant"
    assert messages[2]["role"] == "user"
    tool_results = messages[2]["content"]
    assert tool_results[0]["type"] == "tool_result"
    assert tool_results[0]["content"] == "echo: hi"


def test_agent_detects_repeated_tool_calls(agent):
    calls = [
        FakeMessage(
            [ToolUseBlock(id="tu1", name="echo", input={"message": "loop"}, type="tool_use")],
            stop_reason="tool_use",
        ),
        FakeMessage(
            [ToolUseBlock(id="tu2", name="echo", input={"message": "loop"}, type="tool_use")],
            stop_reason="tool_use",
        ),
    ]
    agent.client.messages.create = MagicMock(side_effect=calls)

    result = agent.run("Loop")
    assert result["stop_reason"] == "loop_detected"
    assert result["iterations"] == 2


def test_agent_hits_max_iterations(agent):
    calls = [
        FakeMessage(
            [ToolUseBlock(id=f"tu{i}", name="echo", input={"message": str(i)}, type="tool_use")],
            stop_reason="tool_use",
        )
        for i in range(6)
    ]
    agent.client.messages.create = MagicMock(side_effect=calls)

    result = agent.run("Keep going")
    assert result["stop_reason"] == "max_iterations"
    assert result["iterations"] == 5


def test_agent_tool_error_is_returned_to_model(agent):
    @registry.register
    def broken() -> str:
        """Always fails."""
        raise RuntimeError("boom")

    calls = [
        FakeMessage(
            [ToolUseBlock(id="tu1", name="broken", input={}, type="tool_use")],
            stop_reason="tool_use",
        ),
        FakeMessage(
            [TextBlock(text="I recovered.", type="text")],
            stop_reason="end_turn",
        ),
    ]
    agent.client.messages.create = MagicMock(side_effect=calls)

    result = agent.run("Break")
    assert result["answer"] == "I recovered."
    assert result["iterations"] == 2

    messages = agent.memory.get_messages()
    tool_results = messages[2]["content"]
    assert tool_results[0]["is_error"] is True
    assert "boom" in tool_results[0]["content"]


def test_agent_malformed_tool_name_is_reported(agent):
    calls = [
        FakeMessage(
            [ToolUseBlock(id="tu1", name="not_a_tool", input={}, type="tool_use")],
            stop_reason="tool_use",
        ),
        FakeMessage(
            [TextBlock(text="I see the error.", type="text")],
            stop_reason="end_turn",
        ),
    ]
    agent.client.messages.create = MagicMock(side_effect=calls)

    result = agent.run("Bad tool")
    assert result["answer"] == "I see the error."
    assert result["iterations"] == 2

    messages = agent.memory.get_messages()
    tool_results = messages[2]["content"]
    assert tool_results[0]["is_error"] is True
    assert "not_a_tool" in tool_results[0]["content"]
