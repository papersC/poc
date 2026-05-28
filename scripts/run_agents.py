"""Run the three-agent pipeline on the corpus."""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import pandas as pd

from dubai_risk.llm import AnthropicClient, LLMConfig, is_api_key_set
from dubai_risk.orchestrator import Orchestrator, OrchestratorConfig


def _score_row(orch, row, save_narratives):
    narr, dt = orch.assess(row)
    out = {
        "project_id": narr.project_id,
        "unified_risk": narr.unified_risk,
        "risk_ci_low": narr.risk_ci_low,
        "risk_ci_high": narr.risk_ci_high,
        "n_sentences": len(narr.sentences),
        "n_cited_sentences": sum(1 for s in narr.sentences if s.citations),
        "expert_risk_label": int(row["expert_risk_label"]),
        "latency_seconds": dt,
    }
    if save_narratives:
        out["narrative"] = narr.model_dump()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="claude-sonnet-4-5")
    ap.add_argument("--self-critique", action="store_true")
    ap.add_argument("--limit", type=int, default=None,
                    help="Optional cap on number of projects to score.")
    ap.add_argument("--workers", type=int, default=1,
                    help="Project-level concurrency. Each worker runs one "
                         "project at a time; within a project the three "
                         "specialist agents already run in parallel.")
    ap.add_argument("--save-narratives", action="store_true",
                    help="Persist full UnifiedNarrative (sentences + "
                         "partials + citations) for each project.")
    args = ap.parse_args()

    df = pd.read_parquet(args.corpus) if args.corpus.endswith(".parquet") else pd.read_csv(args.corpus)
    if args.limit:
        df = df.head(args.limit)

    using_api = is_api_key_set()
    print(f"Using {'real Anthropic API' if using_api else 'deterministic fallback (no API key)'}.")
    llm = AnthropicClient(LLMConfig(model=args.model)) if using_api else None
    orch = Orchestrator(
        llm=llm,
        config=OrchestratorConfig(use_self_critique=args.self_critique),
    )

    rows = [None] * len(df)
    t0 = time.perf_counter()
    if args.workers <= 1:
        for i, (_, row) in enumerate(df.iterrows()):
            rows[i] = _score_row(orch, row, args.save_narratives)
            print(f"  [{i+1}/{len(df)}] {rows[i]['project_id']} "
                  f"R={rows[i]['unified_risk']:.1f} "
                  f"({rows[i]['latency_seconds']:.1f}s)", flush=True)
    else:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(_score_row, orch, row, args.save_narratives): i
                for i, (_, row) in enumerate(df.iterrows())
            }
            done = 0
            for fut in cf.as_completed(futs):
                i = futs[fut]
                rows[i] = fut.result()
                done += 1
                print(f"  [{done}/{len(df)}] {rows[i]['project_id']} "
                      f"R={rows[i]['unified_risk']:.1f} "
                      f"({rows[i]['latency_seconds']:.1f}s)", flush=True)
    elapsed = time.perf_counter() - t0
    t_sum = sum(r["latency_seconds"] for r in rows)
    print(f"Scored {len(rows)} projects in {elapsed:.1f}s wall-clock "
          f"({t_sum/len(rows):.2f}s/project of compute, "
          f"{args.workers}x concurrency).")

    out = {
        "config": {
            "model": args.model,
            "self_critique": args.self_critique,
            "using_api": using_api,
            "workers": args.workers,
            "save_narratives": args.save_narratives,
        },
        "rows": rows,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
