# Dubai Off-Plan Risk: Multi-Agent GenAI Reference Implementation

Reference implementation of the architecture described in
*Multi-Agent Generative-AI for Off-Plan Property Risk Scoring in Dubai*.

## What is in here

```
src/dubai_risk/
  schema.py         Pydantic models for the shared evidence schema (facts,
                    signals, partial assessments, unified narrative).
  corpus.py         Schema-conformant simulated corpus generator.
                    Field names match the DLD Open Data Portal.
  llm.py            Anthropic Claude client wrapper, with a deterministic
                    MockLLM fallback for offline use.
  prompts.py        Prompt templates for the four agents (DHA, ESA, MSA, NSA).
  agents/           Developer History, Escrow Status, Market Signals,
                    Narrative Synthesis. Each agent has a real-LLM path and a
                    deterministic structured-fallback path so the pipeline runs
                    end-to-end without an API key.
  orchestrator.py   State-graph orchestrator. Dispatches the three specialist
                    agents in parallel, then runs the synthesis agent.
  baselines.py      Logistic regression and gradient-boosted trees on the
                    structured features.
  evaluation.py     Spearman ranking correlation, bootstrap CIs,
                    calibration curve, paired-bootstrap significance test,
                    NLI-based faithfulness scaffold.
scripts/
  generate_corpus.py  Build N projects to data/corpus.parquet
  run_baselines.py    Fit + score the non-LLM baselines
  run_agents.py       Run the three-agent pipeline on the corpus
  evaluate.py         Combine + report Table 1 / Table 2 metrics
tests/
  test_basic.py       Smoke tests for schema, corpus, agents, orchestrator
```

## Quick start (no API key required)

```bash
pip install -r requirements.txt
python scripts/generate_corpus.py --n 200 --seed 42 --out data/corpus.parquet
python scripts/run_baselines.py  --corpus data/corpus.parquet --out data/baselines.json
python scripts/run_agents.py     --corpus data/corpus.parquet --out data/agents.json
python scripts/evaluate.py       --baselines data/baselines.json --agents data/agents.json
```

Without an `ANTHROPIC_API_KEY`, `run_agents.py` uses the deterministic
structured-fallback path inside each agent. The fallback honours the same
shared schema and the same numeric signal definitions described in the paper,
so the pipeline produces a complete, citation-bearing run end-to-end.

## With a real Claude Sonnet 4.5 endpoint

```bash
export ANTHROPIC_API_KEY=sk-...
python scripts/run_agents.py --corpus data/corpus.csv --model claude-sonnet-4-5 \
  --workers 2 --save-narratives --out data/agents_real.json
```

`run_agents.py` will then call the real model for each agent. Prompts,
temperature, and token budgets exactly match the paper. `--workers` runs
multiple projects in parallel (each project already runs the three
specialists in parallel, so peak concurrent connections = 3 × workers).
`--save-narratives` persists the full UnifiedNarrative (sentences,
partials, citations) per project, not just the score.

## Interactive web app

```bash
pip install streamlit  # also in requirements.txt
streamlit run app/streamlit_app.py
# or
make app
```

A single-page Streamlit app: pick a sample project from the corpus or
enter custom features, run the three-agent pipeline live, see the
unified risk score, the cited narrative grouped by section, and a
per-specialist breakdown of facts + signals + sub-scores. Real-LLM mode
turns on automatically when `ANTHROPIC_API_KEY` is set; otherwise it
falls back to the deterministic path. The narrative is exportable as
JSON or Markdown.

## What this reference implementation is and is not

It IS:
- A faithful encoding of the architecture, schema, and signal definitions in
  the paper.
- Runnable end-to-end on the simulated corpus with no external dependencies.
- A starting point for plugging in real DLD Open Data Portal endpoints in
  place of `corpus.py`.

It is NOT:
- A connection to live DLD/RERA feeds. Real data ingestion is intentionally
  out of scope of the paper and of this reference implementation.
- Investment advice.
