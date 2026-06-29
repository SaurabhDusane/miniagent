"""@tool decorator and automatic JSON-schema generation."""

import inspect
from typing import Any, Callable, Dict, List, Optional, Type, Union, get_args, get_origin


class ToolRegistry:
    """Global registry of tools that can be passed to Anthropic."""

    def __init__(self) -> None:
        self._tools: Dict[str, Callable[..., Any]] = {}
        self._schemas: Dict[str, Dict[str, Any]] = {}

    def register(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        name = fn.__name__
        self._tools[name] = fn
        self._schemas[name] = _build_schema(fn)
        return fn

    def get_schemas(self) -> List[Dict[str, Any]]:
        return list(self._schemas.values())

    def get_tool(self, name: str) -> Optional[Callable[..., Any]]:
        return self._tools.get(name)

    def execute(self, name: str, arguments: Dict[str, Any]) -> Any:
        if name not in self._tools:
            raise ToolError(f"Tool '{name}' is not registered")
        fn = self._tools[name]
        try:
            return fn(**arguments)
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"Tool '{name}' failed: {exc}") from exc

    def __contains__(self, name: str) -> bool:
        return name in self._tools


class ToolError(Exception):
    """Exception raised when a tool cannot be found or executed."""


registry = ToolRegistry()


def tool(fn: Optional[Callable[..., Any]] = None) -> Callable[..., Any]:
    """Decorator that auto-builds an Anthropic tool schema from a function.

    Can be used bare ``@tool`` or called ``@tool()``.
    """

    def _decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        registry.register(func)
        return func

    if fn is None:
        return _decorator
    return _decorator(fn)


def _build_schema(fn: Callable[..., Any]) -> Dict[str, Any]:
    """Build an Anthropic-compatible tool definition from a function."""
    sig = inspect.signature(fn)
    hints = _get_type_hints_safe(fn)
    description = _extract_description(fn)

    properties: Dict[str, Any] = {}
    required: List[str] = []

    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue
        param_type = hints.get(param_name, param.annotation)
        if param_type is inspect.Parameter.empty:
            param_type = str

        schema, is_optional = _type_to_schema(param_type)
        if param.default is inspect.Parameter.empty and not is_optional:
            required.append(param_name)
        properties[param_name] = schema

    return {
        "name": fn.__name__,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


def _get_type_hints_safe(fn: Callable[..., Any]) -> Dict[str, Any]:
    try:
        return inspect.get_annotations(fn)
    except Exception:  # noqa: BLE001
        return {}


def _extract_description(fn: Callable[..., Any]) -> str:
    doc = inspect.getdoc(fn)
    if not doc:
        return ""
    return doc.strip().split("\n\n", 1)[0].strip()


def _type_to_schema(annotation: Any) -> tuple[Dict[str, Any], bool]:
    """Convert a Python type annotation to a JSON-schema fragment.

    Returns the schema and a boolean indicating whether the type is optional.
    """
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Union:
        non_none = [arg for arg in args if arg is not type(None)]
        is_optional = type(None) in args
        if len(non_none) == 1:
            schema, _ = _type_to_schema(non_none[0])
            return schema, is_optional
        schemas = [_type_to_schema(arg)[0] for arg in non_none]
        return {"anyOf": schemas}, is_optional

    if origin in (list, List):
        if args:
            item_schema, _ = _type_to_schema(args[0])
        else:
            item_schema = {"type": "string"}
        return {"type": "array", "items": item_schema}, False

    if origin in (dict, Dict):
        return {"type": "object"}, False

    mapping = {
        str: {"type": "string"},
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        Any: {"type": "string"},
    }

    schema = mapping.get(annotation, {"type": "string"})
    return schema, False
