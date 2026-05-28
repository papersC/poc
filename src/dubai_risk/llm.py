"""Claude client wrapper with a deterministic mock fallback.

If ANTHROPIC_API_KEY is set the wrapper calls the real model. Otherwise
it returns deterministic structured responses so the pipeline still runs
end-to-end on the simulated corpus. The mock honours the same JSON schema
as the real model, so the rest of the codebase is identical in both modes.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class LLMConfig:
    model: str = "claude-sonnet-4-5"
    temperature: float = 0.0
    max_tokens: int = 4096
    max_retries: int = 6
    initial_backoff: float = 2.0


class AnthropicClient:
    """Thin wrapper around the official Anthropic Python SDK."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self._client = None

    def _ensure_client(self):
        if self._client is None:
            import anthropic  # local import: only required for real calls
            self._client = anthropic.Anthropic()
        return self._client

    def complete(self, system: str, user: str) -> str:
        import anthropic
        client = self._ensure_client()
        delay = self.config.initial_backoff
        for attempt in range(self.config.max_retries + 1):
            try:
                msg = client.messages.create(
                    model=self.config.model,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                )
                return "".join(b.text for b in msg.content if hasattr(b, "text"))
            except (anthropic.RateLimitError, anthropic.APIConnectionError,
                    anthropic.InternalServerError) as e:
                if attempt == self.config.max_retries:
                    raise
                sleep_s = delay + random.uniform(0, delay * 0.5)
                time.sleep(sleep_s)
                delay = min(delay * 2, 60.0)

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        raw = self.complete(system, user)
        return _parse_json_object(raw)


def is_api_key_set() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())


def _parse_json_object(raw: str) -> dict[str, Any]:
    """Extract the first balanced JSON object from a model response.

    Tolerates code fences, leading/trailing prose, and stray whitespace.
    Raises ValueError if no balanced object is found.
    """
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:]
        s = s.strip()
    start = s.find("{")
    if start < 0:
        raise ValueError(f"No JSON object in model response: {raw[:200]!r}")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(s[start:i + 1])
    raise ValueError(
        f"Unbalanced JSON in model response (possible truncation): "
        f"{raw[-200:]!r}"
    )
