"""State-graph orchestrator.

Dispatches the three specialist agents in parallel against their evidence
stores, validates each partial assessment against the shared schema, then
runs the synthesis agent. Latency on the parallel branch is bounded by the
slowest specialist agent, plus the synthesis call.
"""
from __future__ import annotations

import concurrent.futures as cf
from dataclasses import dataclass
from typing import Optional
import time

import pandas as pd

from .agents import (
    DeveloperHistoryAgent,
    EscrowStatusAgent,
    MarketSignalsAgent,
    NarrativeSynthesisAgent,
)
from .llm import AnthropicClient
from .schema import UnifiedNarrative


@dataclass
class OrchestratorConfig:
    use_self_critique: bool = False  # Reflexion-style optional loop


class Orchestrator:
    def __init__(
        self,
        llm: Optional[AnthropicClient] = None,
        config: Optional[OrchestratorConfig] = None,
    ):
        self.llm = llm
        self.config = config or OrchestratorConfig()
        self.dha = DeveloperHistoryAgent()
        self.esa = EscrowStatusAgent()
        self.msa = MarketSignalsAgent()
        self.nsa = NarrativeSynthesisAgent()

    def assess(self, row: pd.Series) -> tuple[UnifiedNarrative, float]:
        """Run the full pipeline. Returns (narrative, wall-clock seconds)."""
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(max_workers=3) as ex:
            f_dha = ex.submit(self.dha.run, row, self.llm)
            f_esa = ex.submit(self.esa.run, row, self.llm)
            f_msa = ex.submit(self.msa.run, row, self.llm)
            dha = f_dha.result()
            esa = f_esa.result()
            msa = f_msa.result()
        narrative = self.nsa.run(
            project_id=str(row["Project"]),
            row=row,
            dha=dha, esa=esa, msa=msa,
            llm=self.llm,
        )
        if self.config.use_self_critique:
            narrative = self._self_critique(narrative)
        return narrative, time.perf_counter() - t0

    def _self_critique(self, narrative: UnifiedNarrative) -> UnifiedNarrative:
        """Reflexion-style optional pass.

        The deterministic fallback path is a no-op: the structured
        narrative is already audited by `assert_cited`. The real-LLM path
        could ask the model to re-check its own output here.
        """
        narrative.assert_cited()
        return narrative
