"""Narrative Synthesis Agent.

Deliberately not a free-form LLM: it accepts the three partial assessments,
validates them, and applies the deterministic reconciliation rules from the
paper (calibrated weights, delta-method CI propagation, citation invariant).
"""
from __future__ import annotations

import json
import math
from typing import Optional

import pandas as pd

from ..llm import AnthropicClient, is_api_key_set
from ..prompts import NSA_SYSTEM, NSA_USER
from ..schema import (
    Citation,
    NarrativeSentence,
    PartialAssessment,
    UnifiedNarrative,
)


DEFAULT_WEIGHTS = {"DHA": 0.40, "ESA": 0.40, "MSA": 0.20}


class NarrativeSynthesisAgent:
    name = "NSA"

    def __init__(self, weights: Optional[dict[str, float]] = None):
        self.weights = weights or dict(DEFAULT_WEIGHTS)
        s = sum(self.weights.values())
        if not math.isclose(s, 1.0, abs_tol=1e-6):
            raise ValueError(f"Synthesis weights must sum to 1.0, got {s}.")

    def _reconcile(
        self,
        dha: PartialAssessment,
        esa: PartialAssessment,
        msa: PartialAssessment,
    ) -> tuple[float, float, float]:
        """Compute (R, CI_lo, CI_hi) by weighted sum + delta-method."""
        w = self.weights
        R = (
            w["DHA"] * dha.partial_risk
            + w["ESA"] * esa.partial_risk
            + w["MSA"] * msa.partial_risk
        )
        # Treat each sub-score CI half-width as ~1.96 * sd; reconstruct sd,
        # combine in quadrature.
        sd_dha = (dha.risk_ci_high - dha.risk_ci_low) / (2 * 1.96 + 1e-9)
        sd_esa = (esa.risk_ci_high - esa.risk_ci_low) / (2 * 1.96 + 1e-9)
        sd_msa = (msa.risk_ci_high - msa.risk_ci_low) / (2 * 1.96 + 1e-9)
        sd_R = math.sqrt(
            (w["DHA"] * sd_dha) ** 2
            + (w["ESA"] * sd_esa) ** 2
            + (w["MSA"] * sd_msa) ** 2
        )
        lo = max(0.0, R - 1.96 * sd_R)
        hi = min(100.0, R + 1.96 * sd_R)
        return float(R), float(lo), float(hi)

    def run(
        self,
        project_id: str,
        row: pd.Series,
        dha: PartialAssessment,
        esa: PartialAssessment,
        msa: PartialAssessment,
        llm: Optional[AnthropicClient] = None,
    ) -> UnifiedNarrative:
        R, lo, hi = self._reconcile(dha, esa, msa)

        if llm is not None and is_api_key_set():
            allowed_uris = sorted({
                c.source_uri
                for p in (dha, esa, msa)
                for f in p.facts
                for c in f.citations
            })
            allowed_uris_block = "\n".join(f"  - {u}" for u in allowed_uris)
            user = NSA_USER.format(
                dha_json=dha.model_dump_json(indent=2),
                esa_json=esa.model_dump_json(indent=2),
                msa_json=msa.model_dump_json(indent=2),
                allowed_uris=allowed_uris_block,
            )
            last_err: Optional[str] = None
            for attempt in range(3):
                effective_user = user if last_err is None else (
                    user
                    + "\n\nPREVIOUS ATTEMPT REJECTED BY THE AUDITOR. "
                    + f"Reason: {last_err}\n"
                    + "Fix every citation so that source_uri is one of the "
                    + "ALLOWED CITATION URIs above, copied verbatim. "
                    + "Try again."
                )
                raw = llm.complete_json(NSA_SYSTEM, effective_user)
                raw["project_id"] = project_id
                raw["unified_risk"] = R
                raw["risk_ci_low"] = lo
                raw["risk_ci_high"] = hi
                raw["partials"] = [
                    dha.model_dump(), esa.model_dump(), msa.model_dump()
                ]
                narr = UnifiedNarrative(**raw)
                try:
                    narr.assert_cited()
                    return narr
                except ValueError as e:
                    last_err = str(e)
            raise ValueError(
                f"Citation invariant still violated after 3 attempts "
                f"for project {project_id}: {last_err}"
            )

        # Deterministic fallback: assemble the narrative from agent facts.
        # Each sentence cites the facts that license it; the citation
        # invariant is enforced explicitly before returning.
        community = row["Master Project"]
        sentences: list[NarrativeSentence] = []

        # Project snapshot: combines all three agents but cites the
        # developer-registry record (which carries project identity).
        sentences.append(NarrativeSentence(
            section="Project Snapshot",
            text=(
                f"Target project {project_id} in {community}, off-plan, "
                f"with regulator-curated evidence available across the "
                f"developer registry, escrow report, and DLD transactions."
            ),
            citations=[dha.facts[0].citations[0]],
        ))

        # Developer.
        sentences.append(NarrativeSentence(
            section="Developer Track Record",
            text=dha.facts[0].statement,
            citations=dha.facts[0].citations,
        ))
        if len(dha.facts) > 1:
            sentences.append(NarrativeSentence(
                section="Developer Track Record",
                text=dha.facts[1].statement,
                citations=dha.facts[1].citations,
            ))

        # Escrow.
        for f in esa.facts:
            sentences.append(NarrativeSentence(
                section="Escrow and Construction Progress",
                text=f.statement,
                citations=f.citations,
            ))

        # Market.
        for f in msa.facts:
            sentences.append(NarrativeSentence(
                section="Market Environment",
                text=f.statement,
                citations=f.citations,
            ))

        # Bottom line: combines facts across agents.
        band = (
            "low risk" if R < 25 else
            "moderate risk" if R < 50 else
            "elevated risk" if R < 75 else
            "high risk"
        )
        bottom_cites = [
            dha.facts[0].citations[0],
            esa.facts[0].citations[0],
            msa.facts[0].citations[0],
        ]
        sentences.append(NarrativeSentence(
            section="Bottom Line",
            text=(
                f"Combined risk score R={R:.1f}/100 ({band}); 95% CI "
                f"[{lo:.1f}, {hi:.1f}]. The developer record, escrow "
                f"trajectory, and market environment have been combined "
                f"using the calibrated weights "
                f"({self.weights['DHA']:.2f}, {self.weights['ESA']:.2f}, "
                f"{self.weights['MSA']:.2f})."
            ),
            citations=bottom_cites,
        ))

        narrative = UnifiedNarrative(
            project_id=project_id,
            unified_risk=R,
            risk_ci_low=lo,
            risk_ci_high=hi,
            sentences=sentences,
            partials=[dha, esa, msa],
        )
        narrative.assert_cited()
        return narrative
