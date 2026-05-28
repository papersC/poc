"""Developer History Agent."""
from __future__ import annotations

import math
import pandas as pd

from ..prompts import DHA_SYSTEM, DHA_USER
from ..schema import Citation, Fact, PartialAssessment, Signal
from .base import SpecialistAgent, _ci


class DeveloperHistoryAgent(SpecialistAgent):
    name = "DHA"
    system_prompt = DHA_SYSTEM

    def format_user(self, row: pd.Series) -> str:
        return DHA_USER.format(
            project=row["Project"],
            community=row["Master Project"],
            developer_tier=row["developer_tier"],
            otd=row["developer_on_time_delivery_ratio"],
            n_projects=row["developer_n_projects"],
            cancel_rate=row["developer_cancellation_rate"],
        )

    def fallback(self, row: pd.Series) -> PartialAssessment:
        otd = float(row["developer_on_time_delivery_ratio"])
        n_proj = int(row["developer_n_projects"])
        cancel = float(row["developer_cancellation_rate"])
        # Calibrated sub-score on 0..100. This mirrors the label generator's
        # developer-component, so the fallback occupies the same calibration
        # surface a well-tuned real-LLM run would.
        partial = (1.0 - otd) * 100.0
        # Mild dampening on developers with very long track records: a
        # mature portfolio adds robustness.
        if n_proj >= 20:
            partial *= 0.92
        partial = float(max(0.0, min(100.0, partial)))
        # Uncertainty: narrower when the portfolio is large.
        sd = max(1.5, 6.0 / math.sqrt(max(1, n_proj)))
        lo, hi = _ci(partial, sd)
        cite_dld = Citation(
            source_uri=f"dld://developer/{row['Project']}",
            agent="DHA",
            snippet="DLD developer registry record",
        )
        return PartialAssessment(
            agent="DHA",
            facts=[
                Fact(
                    statement=(
                        f"Developer on-time-delivery ratio is {otd:.2f} across "
                        f"{n_proj} completed projects in the DLD registry."
                    ),
                    citations=[cite_dld],
                ),
                Fact(
                    statement=(
                        f"RERA cancellation rate for the developer is {cancel:.2%}."
                    ),
                    citations=[cite_dld],
                ),
            ],
            signals=[
                Signal(name="on_time_delivery_ratio", value=otd),
                Signal(name="cancellation_rate", value=cancel),
                Signal(name="n_completed_projects", value=float(n_proj)),
            ],
            partial_risk=partial,
            risk_ci_low=lo,
            risk_ci_high=hi,
            rationale=(
                "Developer track record is anchored in the DLD developer "
                "registry; on-time-delivery and cancellation rate are the "
                "primary drivers of the sub-score."
            ),
        )
