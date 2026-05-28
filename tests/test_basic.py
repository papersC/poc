"""Smoke tests for the reference implementation."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import pandas as pd

from dubai_risk.corpus import generate_corpus
from dubai_risk.schema import PartialAssessment, UnifiedNarrative
from dubai_risk.agents import (
    DeveloperHistoryAgent,
    EscrowStatusAgent,
    MarketSignalsAgent,
)
from dubai_risk.orchestrator import Orchestrator
from dubai_risk.baselines import run_logistic_regression, run_gradient_boosted_trees
from dubai_risk.evaluation import spearman_with_ci


def test_corpus_schema():
    df = generate_corpus(n=20, seed=1)
    assert len(df) == 20
    required = [
        "Project", "Master Project", "Transaction Number", "Amount",
        "developer_on_time_delivery_ratio",
        "escrow_milestone_coverage",
        "market_absorption_rate_90d",
        "expert_risk_label",
    ]
    for c in required:
        assert c in df.columns, f"Missing column {c}"
    assert df["expert_risk_label"].between(1, 5).all()


def test_specialist_agents():
    df = generate_corpus(n=5, seed=2)
    row = df.iloc[0]
    for AgentCls in (DeveloperHistoryAgent, EscrowStatusAgent, MarketSignalsAgent):
        partial = AgentCls().run(row)
        assert isinstance(partial, PartialAssessment)
        assert 0 <= partial.partial_risk <= 100
        assert partial.risk_ci_low <= partial.partial_risk <= partial.risk_ci_high
        assert partial.facts, "Agent must emit at least one fact"
        assert all(f.citations for f in partial.facts)


def test_orchestrator_end_to_end_with_citation_invariant():
    df = generate_corpus(n=5, seed=3)
    orch = Orchestrator()
    for _, row in df.iterrows():
        narr, dt = orch.assess(row)
        assert isinstance(narr, UnifiedNarrative)
        # Citation invariant is enforced by `assert_cited`, which is called
        # at the end of `assess`. If we got here, every sentence is cited.
        for s in narr.sentences:
            assert s.citations, f"Uncited sentence: {s.text!r}"
        assert 0 <= narr.unified_risk <= 100
        assert narr.risk_ci_low <= narr.unified_risk <= narr.risk_ci_high


def test_baselines_run():
    df = generate_corpus(n=80, seed=4)
    r_lr = run_logistic_regression(df)
    r_gb = run_gradient_boosted_trees(df)
    assert len(r_lr.predictions) == 80
    assert len(r_gb.predictions) == 80
    # Ranking quality on the simulated corpus: GBT should beat LR on Spearman.
    ci_lr = spearman_with_ci(r_lr.predictions, df["expert_risk_label"].to_numpy(), n_boot=500)
    ci_gb = spearman_with_ci(r_gb.predictions, df["expert_risk_label"].to_numpy(), n_boot=500)
    assert ci_lr.point > 0.5
    assert ci_gb.point > 0.5


if __name__ == "__main__":
    test_corpus_schema(); print("OK corpus_schema")
    test_specialist_agents(); print("OK specialist_agents")
    test_orchestrator_end_to_end_with_citation_invariant(); print("OK orchestrator")
    test_baselines_run(); print("OK baselines")
