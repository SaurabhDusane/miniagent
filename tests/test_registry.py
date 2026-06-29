"""Tests for the @tool decorator and schema generation."""

from typing import Any, Dict, List, Optional

import pytest

from miniagent.tools.registry import ToolError, ToolRegistry, tool


@pytest.fixture(autouse=True)
def isolated_registry():
    """Provide a fresh registry for every test."""
    registry = ToolRegistry()
    original = tool.__globals__["registry"]
    tool.__globals__["registry"] = registry
    yield registry
    tool.__globals__["registry"] = original


def test_bare_tool_decorator_registers_function(isolated_registry):
    @tool
    def greet(name: str) -> str:
        """Greet someone by name."""
        return f"Hello, {name}!"

    assert "greet" in isolated_registry
    schema = isolated_registry.get_schemas()[0]
    assert schema["name"] == "greet"
    assert "Greet someone by name" in schema["description"]


def test_called_tool_decorator_registers_function(isolated_registry):
    @tool()
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    assert "add" in isolated_registry


def test_schema_types_and_required_fields(isolated_registry):
    @tool()
    def sample(
        text: str,
        count: int,
        ratio: float,
        flag: bool,
        items: List[str],
        mapping: Dict[str, int],
        optional: Optional[str] = None,
    ) -> str:
        """Sample tool demonstrating schema generation."""
        return "ok"

    schema = isolated_registry.get_schemas()[0]
    props = schema["input_schema"]["properties"]
    assert props["text"]["type"] == "string"
    assert props["count"]["type"] == "integer"
    assert props["ratio"]["type"] == "number"
    assert props["flag"]["type"] == "boolean"
    assert props["items"]["type"] == "array"
    assert props["mapping"]["type"] == "object"
    assert props["optional"]["type"] == "string"

    required = schema["input_schema"]["required"]
    assert "optional" not in required
    for field in ("text", "count", "ratio", "flag", "items", "mapping"):
        assert field in required


def test_tool_execution_success(isolated_registry):
    @tool()
    def multiply(x: int, y: int) -> int:
        """Multiply two numbers."""
        return x * y

    result = isolated_registry.execute("multiply", {"x": 3, "y": 4})
    assert result == 12


def test_tool_error_for_unregistered_tool(isolated_registry):
    with pytest.raises(ToolError):
        isolated_registry.execute("missing_tool", {})


def test_tool_error_wraps_function_exception(isolated_registry):
    @tool()
    def explode() -> str:
        """Always raises."""
        raise ValueError("boom")

    with pytest.raises(ToolError):
        isolated_registry.execute("explode", {})


def test_malformed_arguments_still_callable(isolated_registry):
    @tool()
    def concat(a: str, b: str) -> str:
        """Concatenate two strings."""
        return a + b

    with pytest.raises(ToolError):
        isolated_registry.execute("concat", {"a": "hello"})
