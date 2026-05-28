"""Specialist agents and the synthesis agent.

Each agent has a `run(row, llm)` method. If `llm` has an API key it calls
the real Claude model with the prompt template; otherwise it uses the
deterministic structured-fallback path so the pipeline still runs.
"""
from .developer import DeveloperHistoryAgent
from .escrow import EscrowStatusAgent
from .market import MarketSignalsAgent
from .synthesis import NarrativeSynthesisAgent

__all__ = [
    "DeveloperHistoryAgent",
    "EscrowStatusAgent",
    "MarketSignalsAgent",
    "NarrativeSynthesisAgent",
]
