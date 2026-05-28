"""Schema-conformant simulated corpus of Dubai off-plan projects.

Field names match the live DLD Open Data Portal Transactions tab:
Transaction Number, Date, Type/Sub-Type, Registration Type, Free-Hold flag,
Usage, Area, Property Type/Sub-Type, Amount, Property Size, Transaction Size,
Rooms, Parking, Master Project, Project, Buyers, Sellers.

Per-project value distributions are calibrated against published DLD
aggregates. The corpus is intended for benchmarking the architecture, not
for production accuracy. See the paper's Provenance and Honesty Statement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


DUBAI_COMMUNITIES = [
    "Dubai Marina", "Downtown Dubai", "Palm Jumeirah", "Business Bay",
    "Jumeirah Village Circle", "Dubai Hills Estate", "Arabian Ranches",
    "Mohammed bin Rashid City", "Dubai Creek Harbour", "Jumeirah Lake Towers",
    "City Walk", "Bluewaters Island",
]

DEVELOPER_TIERS = [
    ("Tier-1 A", 0.93, 0.04),
    ("Tier-1 B", 0.88, 0.06),
    ("Tier-2 A", 0.80, 0.08),
    ("Tier-2 B", 0.72, 0.10),
    ("Tier-3",   0.62, 0.12),
]


def _draw_developer(rng: np.random.Generator) -> tuple[str, float]:
    name, mean, sd = DEVELOPER_TIERS[rng.integers(0, len(DEVELOPER_TIERS))]
    otd = float(np.clip(rng.normal(mean, sd), 0.0, 1.0))
    return name, otd


def _escrow_trajectory(rng: np.random.Generator) -> dict:
    completion = float(rng.beta(3, 2))  # skewed toward partial-completion
    slope = float(np.clip(rng.normal(1.8, 0.5), 0.5, 3.0))  # %/month
    slope_sd = float(np.clip(rng.normal(0.3, 0.1), 0.05, 1.0))
    disb_to_coll = float(np.clip(completion + rng.normal(0.05, 0.05), 0.1, 0.99))
    milestone_cov = float(np.clip(rng.normal(0.97, 0.03), 0.5, 1.0))
    return dict(
        construction_completion=completion,
        construction_slope_pct_per_month=slope,
        construction_slope_sd=slope_sd,
        disbursement_to_collection=disb_to_coll,
        milestone_coverage=milestone_cov,
    )


def _market_signals(rng: np.random.Generator) -> dict:
    psf_pct = float(np.clip(rng.beta(2, 2) * 100, 1, 99))
    absorption = float(np.clip(rng.lognormal(np.log(0.27), 0.4), 0.05, 1.0))
    yield_pct = float(np.clip(rng.normal(6.2, 0.8), 3.0, 10.0))
    pipeline = int(np.clip(rng.lognormal(np.log(1200), 0.5), 50, 8000))
    return dict(
        price_psf_percentile=psf_pct,
        absorption_rate_90d=absorption,
        rental_yield_pct=yield_pct,
        supply_pipeline_units=pipeline,
    )


def _label_risk(otd: float, esc: dict, mkt: dict) -> int:
    """Five-point risk label (1=lowest risk, 5=highest).

    Constructed from the same signals an expert analyst would consult.
    """
    risk = 0.0
    # Developer reliability: weight 0.40
    risk += (1.0 - otd) * 100 * 0.40
    # Escrow trajectory: weight 0.40
    esc_score = (
        (1.0 - esc["disbursement_to_collection"]) * 50
        + (1.0 - esc["milestone_coverage"]) * 100
        + max(0, 1.5 - esc["construction_slope_pct_per_month"]) * 20
    )
    risk += esc_score * 0.40
    # Market conditions: weight 0.20
    mkt_score = (
        abs(mkt["price_psf_percentile"] - 50) * 0.5
        + max(0, 0.20 - mkt["absorption_rate_90d"]) * 200
        + max(0, mkt["supply_pipeline_units"] - 1500) / 50
    )
    risk += mkt_score * 0.20
    # Bin to 1..5 by approximate quintile thresholds.
    if risk < 12:   return 1
    if risk < 22:   return 2
    if risk < 32:   return 3
    if risk < 45:   return 4
    return 5


def generate_corpus(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Generate `n` schema-conformant projects with risk labels.

    Columns include DLD Open Data Portal field names plus the derived
    structured signals used by the agents and baselines.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        community = DUBAI_COMMUNITIES[rng.integers(0, len(DUBAI_COMMUNITIES))]
        dev_tier, otd = _draw_developer(rng)
        esc = _escrow_trajectory(rng)
        mkt = _market_signals(rng)
        risk = _label_risk(otd, esc, mkt)
        rows.append({
            # DLD Open Data Portal field names
            "Project": f"PRJ-{i:05d}",
            "Master Project": community,
            "Transaction Number": f"TXN-{i:07d}",
            "Transaction Date": pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(rng.integers(0, 365))),
            "Transaction Type": "Sales",
            "Transaction Sub Type": "Off-Plan",
            "Registration Type": "Initial",
            "Free Hold": True,
            "Usage": "Residential",
            "Area": community,
            "Property Type": "Unit",
            "Property Sub Type": "Apartment",
            "Amount": float(rng.normal(2_500_000, 800_000)),
            "Property Size": float(rng.normal(1100, 250)),
            "Transaction Size": float(rng.normal(1100, 250)),
            "Rooms": int(rng.choice([1, 2, 3, 4], p=[0.2, 0.45, 0.25, 0.10])),
            "Parking": int(rng.choice([1, 2], p=[0.7, 0.3])),
            "Buyers": 1,
            "Sellers": 1,
            # Developer signals
            "developer_tier": dev_tier,
            "developer_on_time_delivery_ratio": otd,
            "developer_n_projects": int(rng.integers(5, 40)),
            "developer_cancellation_rate": float(np.clip(rng.beta(1, 25), 0, 0.5)),
            # Escrow signals
            **{f"escrow_{k}": v for k, v in esc.items()},
            # Market signals
            **{f"market_{k}": v for k, v in mkt.items()},
            # Label
            "expert_risk_label": risk,
        })
    df = pd.DataFrame(rows)
    return df
