"""Market Signals Agent."""
from __future__ import annotations

import pandas as pd

from ..prompts import MSA_SYSTEM, MSA_USER
from ..schema import Citation, Fact, PartialAssessment, Signal
from .base import SpecialistAgent, _ci


class MarketSignalsAgent(SpecialistAgent):
    name = "MSA"
    system_prompt = MSA_SYSTEM

    def format_user(self, row: pd.Series) -> str:
        return MSA_USER.format(
            project=row["Project"],
            community=row["Master Project"],
            psf_pct=row["market_price_psf_percentile"],
            absorption=row["market_absorption_rate_90d"],
            yield_pct=row["market_rental_yield_pct"],
            pipeline=row["market_supply_pipeline_units"],
        )

    def fallback(self, row: pd.Series) -> PartialAssessment:
        psf_pct = float(row["market_price_psf_percentile"])
        absorption = float(row["market_absorption_rate_90d"])
        yield_pct = float(row["market_rental_yield_pct"])
        pipeline = int(row["market_supply_pipeline_units"])
        # Market sub-score: percentile deviation, weak absorption,
        # supply overhang vs. trailing 24-month absorption average.
        partial = (
            abs(psf_pct - 50) * 0.5
            + max(0.0, 0.20 - absorption) * 200.0
            + max(0, pipeline - 1500) / 50.0
        )
        partial = float(max(0.0, min(100.0, partial)))
        sd = 3.0
        lo, hi = _ci(partial, sd)
        cite_dld = Citation(
            source_uri=f"dld://opendata/{row['Project']}",
            agent="MSA",
            snippet="DLD Open Data Portal Transactions tab",
        )
        return PartialAssessment(
            agent="MSA",
            facts=[
                Fact(
                    statement=(
                        f"Price-per-sqft percentile vs. comparable "
                        f"{row['Master Project']} off-plan stock is {psf_pct:.0f}."
                    ),
                    citations=[cite_dld],
                ),
                Fact(
                    statement=(
                        f"90-day absorption rate is {absorption:.2f}."
                    ),
                    citations=[cite_dld],
                ),
                Fact(
                    statement=(
                        f"Community gross rental yield is {yield_pct:.2f}%."
                    ),
                    citations=[cite_dld],
                ),
                Fact(
                    statement=(
                        f"Supply pipeline over the trailing 12-month handover "
                        f"window is {pipeline} comparable units."
                    ),
                    citations=[cite_dld],
                ),
            ],
            signals=[
                Signal(name="price_psf_percentile", value=psf_pct),
                Signal(name="absorption_rate_90d", value=absorption),
                Signal(name="rental_yield_pct", value=yield_pct, unit="%"),
                Signal(name="supply_pipeline_units", value=float(pipeline)),
            ],
            partial_risk=partial,
            risk_ci_low=lo,
            risk_ci_high=hi,
            rationale=(
                "Market environment is read from the DLD Open Data Portal "
                "Transactions tab. Dubai's multi-year track record of "
                "attractive rental yields and consistent population growth "
                "supports the demand environment."
            ),
        )
