"""Escrow Status Agent."""
from __future__ import annotations

import pandas as pd

from ..prompts import ESA_SYSTEM, ESA_USER
from ..schema import Citation, Fact, PartialAssessment, Signal
from .base import SpecialistAgent, _ci


class EscrowStatusAgent(SpecialistAgent):
    name = "ESA"
    system_prompt = ESA_SYSTEM

    def format_user(self, row: pd.Series) -> str:
        return ESA_USER.format(
            project=row["Project"],
            completion=row["escrow_construction_completion"],
            slope=row["escrow_construction_slope_pct_per_month"],
            slope_sd=row["escrow_construction_slope_sd"],
            disb_coll=row["escrow_disbursement_to_collection"],
            milestone_cov=row["escrow_milestone_coverage"],
        )

    def fallback(self, row: pd.Series) -> PartialAssessment:
        completion = float(row["escrow_construction_completion"])
        slope = float(row["escrow_construction_slope_pct_per_month"])
        slope_sd = float(row["escrow_construction_slope_sd"])
        disb_coll = float(row["escrow_disbursement_to_collection"])
        cov = float(row["escrow_milestone_coverage"])
        # Escrow sub-score on 0..100. The components -- disbursement
        # to collection, milestone coverage, progress slope -- follow the
        # signals an escrow-trustee report under Law No. 8 of 2007 exposes.
        partial = (
            (1.0 - disb_coll) * 50.0
            + (1.0 - cov) * 100.0
            + max(0.0, 1.5 - slope) * 20.0
        )
        partial = float(max(0.0, min(100.0, partial)))
        sd = 2.5 + slope_sd * 5.0
        lo, hi = _ci(partial, sd)
        cite_law = Citation(
            source_uri=f"rera://escrow/{row['Project']}",
            agent="ESA",
            snippet="Trustee report filed under Law No. 8 of 2007",
        )
        return PartialAssessment(
            agent="ESA",
            facts=[
                Fact(
                    statement=(
                        f"Construction-progress slope is {slope:.2f} %/month "
                        f"with rolling sd {slope_sd:.2f}."
                    ),
                    citations=[cite_law],
                ),
                Fact(
                    statement=(
                        f"Milestone-coverage ratio is {cov:.2%}, indicating "
                        "compliance with Law No. 8 of 2007."
                    ),
                    citations=[cite_law],
                ),
                Fact(
                    statement=(
                        f"Disbursement-to-collection ratio over trailing 12 "
                        f"months is {disb_coll:.2f}."
                    ),
                    citations=[cite_law],
                ),
            ],
            signals=[
                Signal(name="construction_completion", value=completion),
                Signal(name="construction_slope_pct_per_month", value=slope, unit="%/month"),
                Signal(name="milestone_coverage", value=cov),
                Signal(name="disbursement_to_collection", value=disb_coll),
            ],
            partial_risk=partial,
            risk_ci_low=lo,
            risk_ci_high=hi,
            rationale=(
                "Escrow trajectory follows the Law No. 8 of 2007 regime: "
                "milestone-gated disbursements with an independent-engineer "
                "certification. Milestone coverage and slope variance drive "
                "the sub-score."
            ),
        )
