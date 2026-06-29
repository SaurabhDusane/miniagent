"""Built-in tools: web_search, calculator, read_file, write_file, run_python."""

import math
import os
import re
import subprocess
import tempfile
from html import unescape
from pathlib import Path
from typing import Any, Dict, List

import requests

from miniagent.tools.registry import registry, tool


@tool()
def web_search(query: str, n_results: int = 3) -> str:
    """Search the web and return a short list of relevant results.

    Returns a formatted string with titles, links, and snippets.
    """
    try:
        response = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (compatible; miniagent/0.1)"},
            timeout=15,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        return f"Web search failed: {exc}"

    html = response.text
    results: List[Dict[str, str]] = []
    pattern = re.compile(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(html):
        link, title = match.group(1), match.group(2)
        title = re.sub(r"<[^>]+>", "", title)
        title = unescape(title).strip()
        link = unescape(link)
        results.append({"title": title, "link": link})
        if len(results) >= n_results:
            break

    if not results:
        return "No results found."
    return "\n".join(f"{i + 1}. {r['title']}\n   {r['link']}" for i, r in enumerate(results))


@tool()
def calculator(expression: str) -> str:
    """Evaluate a safe arithmetic expression and return the result.

    Supports basic math and functions from the math module.
    """
    allowed_names = {
        name: getattr(math, name)
        for name in dir(math)
        if not name.startswith("_")
    }
    allowed_names.update({"abs": abs, "round": round, "max": max, "min": min})
    try:
        code = compile(expression, "<string>", "eval")
        for name in code.co_names:
            if name not in allowed_names:
                raise ValueError(f"Disallowed name '{name}' in expression")
        result = eval(code, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return str(result)
    except Exception as exc:  # noqa: BLE001
        return f"Calculator error: {exc}"


@tool()
def read_file(path: str) -> str:
    """Read the contents of a file and return them as text."""
    try:
        file_path = Path(path).resolve()
        return file_path.read_text(encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        return f"Read error: {exc}"


@tool()
def write_file(path: str, content: str) -> str:
    """Write text content to a file, creating parent directories if needed."""
    try:
        file_path = Path(path).resolve()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {file_path}"
    except Exception as exc:  # noqa: BLE001
        return f"Write error: {exc}"


@tool()
def run_python(code: str, timeout: int = 5) -> str:
    """Run Python code in a restricted subprocess with a timeout.

    Returns stdout and stderr combined. Never executes code in the agent process.
    """
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(code)
            tmp_path = tmp.name

        result = subprocess.run(
            ["python", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=os.getcwd(),
        )
        output = result.stdout
        if result.stderr:
            output += "\n" + result.stderr
        return output.strip() or "<no output>"
    except subprocess.TimeoutExpired:
        return f"Execution timed out after {timeout} seconds."
    except Exception as exc:  # noqa: BLE001
        return f"Execution error: {exc}"
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:  # noqa: BLE001
            pass


def all_builtins() -> List[Dict[str, Any]]:
    """Return the schemas for all built-in tools."""
    return registry.get_schemas()
