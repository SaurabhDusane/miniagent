"""Conversation memory with token-budget trimming."""

import json
from typing import Any, Dict, List, Optional, Union


class ConversationMemory:
    """Keeps conversation turns and trims oldest non-essential turns when over budget."""

    def __init__(self, token_budget: int = 8000, system_prompt: Optional[str] = None) -> None:
        self.token_budget = token_budget
        self.system_prompt = system_prompt
        self._messages: List[Dict[str, Any]] = []

    def add_user(self, content: Union[str, List[Dict[str, Any]]]) -> None:
        self._messages.append({"role": "user", "content": content})
        self.trim()

    def add_assistant(self, content: Union[str, List[Dict[str, Any]]]) -> None:
        self._messages.append({"role": "assistant", "content": content})
        self.trim()

    def add_tool_results(self, results: List[Dict[str, Any]]) -> None:
        if results:
            self._messages.append({"role": "user", "content": results})
            self.trim()

    def get_messages(self) -> List[Dict[str, Any]]:
        return list(self._messages)

    def trim(self) -> None:
        """Trim oldest complete assistant-user turns while preserving the first and latest user turns."""
        while self._messages and self._estimate_tokens() > self.token_budget:
            if len(self._messages) < 4:
                break

            # Find the oldest assistant message after the first user turn.
            assistant_index: Optional[int] = None
            for idx, msg in enumerate(self._messages[1:], start=1):
                if msg["role"] == "assistant":
                    assistant_index = idx
                    break

            if assistant_index is None or assistant_index + 1 >= len(self._messages):
                break

            # Remove the assistant message and the following user message (tool results).
            del self._messages[assistant_index : assistant_index + 2]

    def _estimate_tokens(self) -> int:
        """Approximate token count from serialized message content."""
        total_chars = 0
        for msg in self._messages:
            content = msg["content"]
            if isinstance(content, str):
                total_chars += len(content)
            else:
                total_chars += len(json.dumps(content, default=str))
        # Heuristic: ~4 characters per token.
        return total_chars // 4

    def __len__(self) -> int:
        return len(self._messages)
