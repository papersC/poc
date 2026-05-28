"""Common base for the three specialist agents."""
from __future__ import annotations

import json
import math
from typing import Any
import pandas as pd
from pydantic import ValidationError

from ..schema import PartialAssessment
from ..llm import AnthropicClient, is_api_key_set


def _sanitize_partial(raw: dict[str, Any]) -> dict[str, Any]:
    """Drop obviously-malformed entries before strict schema validation.

    The LLM occasionally emits null values for signals it couldn't compute.
    Signals are decorative metadata downstream (the score uses partial_risk
    directly), so dropping null-valued ones is safe and preserves the rest
    of the assessment.
    """
    if "signals" in raw and isinstance(raw["signals"], list):
        raw["signals"] = [
            s for s in raw["signals"]
            if isinstance(s, dict) and s.get("value") is not None
        ]
    if "facts" in raw and isinstance(raw["facts"], list):
        raw["facts"] = [
            f for f in raw["facts"]
            if isinstance(f, dict)
            and f.get("statement")
            and f.get("citations")
        ]
    return raw


class SpecialistAgent:
    """Base specialist agent.

    Subclasses implement:
      - `system_prompt`: the agent's system instructions
      - `format_user`: turn a corpus row into the user message
      - `fallback`: deterministic structured assessment when no API key
    """

    name: str
    system_prompt: str

    def format_user(self, row: pd.Series) -> str:  # pragma: no cover
        raise NotImplementedError

    def fallback(self, row: pd.Series) -> PartialAssessment:  # pragma: no cover
        raise NotImplementedError

    def run(self, row: pd.Series, llm: AnthropicClient | None = None) -> PartialAssessment:
        if llm is not None and is_api_key_set():
            user = self.format_user(row)
            last_err: str | None = None
            for attempt in range(3):
                effective_user = user if last_err is None else (
                    user
                    + "\n\nPREVIOUS ATTEMPT REJECTED BY THE SCHEMA VALIDATOR. "
                    + f"Reason: {last_err}\n"
                    + "Re-emit the JSON object. Every signal must have a "
                    + "numeric 'value' (no nulls). Every fact must have a "
                    + "non-empty 'statement' and at least one citation. "
                    + "Try again."
                )
                raw = llm.complete_json(self.system_prompt, effective_user)
                raw = _sanitize_partial(raw)
                try:
                    return PartialAssessment(**raw)
                except ValidationError as e:
                    last_err = str(e)
            raise ValueError(
                f"{self.name} produced an invalid PartialAssessment after "
                f"3 attempts: {last_err}"
            )
        # Deterministic fallback so the pipeline runs without an API key.
        return self.fallback(row)


def _ci(mean: float, sd: float) -> tuple[float, float]:
    lo = max(0.0, mean - 1.96 * sd)
    hi = min(100.0, mean + 1.96 * sd)
    return lo, hi
