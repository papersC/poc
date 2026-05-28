"""Combine baseline + agent results and report headline metrics."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np

from dubai_risk.evaluation import spearman_with_ci, paired_bootstrap_pvalue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", required=True)
    ap.add_argument("--agents", required=True)
    args = ap.parse_args()

    with open(args.baselines) as f:
        baselines = json.load(f)
    with open(args.agents) as f:
        agents = json.load(f)

    expert = np.array([r["expert_risk_label"] for r in agents["rows"]])
    agent_pred = np.array([r["unified_risk"] for r in agents["rows"]])

    print("=" * 64)
    print("Headline metrics on the simulated corpus (Spearman rho, 95% CI):")
    print("=" * 64)

    for name, res in baselines.items():
        # baselines were scored on the full corpus; truncate to the agent
        # subset if `run_agents.py` was run with --limit.
        proj_to_idx = {p: i for i, p in enumerate(res["project_id"])}
        idx = [proj_to_idx[r["project_id"]] for r in agents["rows"]]
        b_pred = np.array(res["predictions"])[idx]
        ci = spearman_with_ci(b_pred, expert, n_boot=2000)
        print(f"  {name:32s}  {ci.fmt()}")

    ci = spearman_with_ci(agent_pred, expert, n_boot=2000)
    label = "three-agent" + ("+self-critique" if agents["config"]["self_critique"] else "")
    print(f"  {label:32s}  {ci.fmt()}")

    print()
    print("Pairwise paired-bootstrap p-values vs three-agent:")
    for name, res in baselines.items():
        proj_to_idx = {p: i for i, p in enumerate(res["project_id"])}
        idx = [proj_to_idx[r["project_id"]] for r in agents["rows"]]
        b_pred = np.array(res["predictions"])[idx]
        p = paired_bootstrap_pvalue(agent_pred, b_pred, expert, n_boot=2000)
        print(f"  vs {name:30s}  p = {p:.4f}")

    # Citation invariant audit summary.
    n_sent = sum(r["n_sentences"] for r in agents["rows"])
    n_cited = sum(r["n_cited_sentences"] for r in agents["rows"])
    print()
    print(f"Citation invariant: {n_cited}/{n_sent} sentences cited "
          f"({n_cited/max(1,n_sent):.1%}).")


if __name__ == "__main__":
    main()
