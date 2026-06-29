"""Configuration: model, limits, token budget."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    model: str = "claude-sonnet-4-6"
    max_iterations: int = 10
    token_budget: int = 8000
    log_path: str = "miniagent_trace.jsonl"

    @property
    def api_key(self) -> str:
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is required")
        return key


settings = Settings()
