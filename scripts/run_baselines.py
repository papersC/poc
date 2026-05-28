"""Fit and score the non-LLM baselines on the corpus."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import pandas as pd

from dubai_risk.baselines import (
    run_logistic_regression,
    run_gradient_boosted_trees,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_parquet(args.corpus) if args.corpus.endswith(".parquet") else pd.read_csv(args.corpus)

    results = {}
    for fn in (run_logistic_regression, run_gradient_boosted_trees):
        r = fn(df)
        print(f"{r.name}: fit={r.fit_time:.3f}s, inf/project={r.inference_time*1000:.2f}ms")
        results[r.name] = {
            "predictions": r.predictions.tolist(),
            "expert_label": df["expert_risk_label"].tolist(),
            "project_id": df["Project"].tolist(),
            "fit_seconds": r.fit_time,
            "inference_seconds_per_project": r.inference_time,
        }
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
