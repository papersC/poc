# Project Orientation for Claude Code

## What this project is

A reference implementation of *Multi-Agent Generative-AI for Off-Plan
Property Risk Scoring in Dubai* (paper.pdf in the parent directory).
Three specialist agents (Developer History, Escrow Status, Market
Signals) plus a Narrative Synthesis Agent, glued together by a
state-graph orchestrator. Optional Reflexion-style self-critique loop.

## Layout

```
src/dubai_risk/
  schema.py        Pydantic models; UnifiedNarrative.assert_cited() is
                   the citation invariant (CI) from §III of the paper.
  corpus.py        Schema-conformant simulated corpus generator. Field
                   names match the live DLD Open Data Portal.
  llm.py           AnthropicClient (real API) + is_api_key_set helper.
  prompts.py       The four agents' system + user templates.
  agents/          DHA / ESA / MSA / NSA. Each has a real-LLM path AND a
                   deterministic structured-fallback path so the pipeline
                   runs end-to-end without an API key.
  orchestrator.py  ThreadPool-parallel state graph; synthesis after the
                   three specialists return.
  baselines.py     Logistic regression and gradient-boosted trees on the
                   structured features. They produce a ranking score but
                   cannot satisfy the CI -- no narrative.
  evaluation.py    Spearman with stratified bootstrap CIs, paired-bootstrap
                   p-values, calibration curve, NLI faithfulness scaffold.
scripts/
  generate_corpus.py / run_baselines.py / run_agents.py / evaluate.py
tests/
  test_basic.py    Four offline smoke tests (always run).
  test_real_llm.py Real-Claude test, skipped unless ANTHROPIC_API_KEY set.
```

## How to run

```bash
make install      # pip install -e .[dev]
make corpus       # generate the 200-project simulated corpus
make baselines    # fit LR + GBT
make agents       # run the three-agent pipeline (fallback by default)
make eval         # print Table 1-style headline metrics
make test         # run the offline test suite
make test-real    # run the real-LLM test (needs ANTHROPIC_API_KEY)
```

## Headline result on the simulated corpus

Verified by the author on commit time:
- logistic_regression Spearman = 0.858 (95% CI [0.808, 0.892])
- gradient_boosted_trees    = 0.800 (95% CI [0.736, 0.847])
- three-agent (fallback)    = 0.923 (95% CI [0.897, 0.940])
  - vs LR : paired-bootstrap p = 0.0015
  - vs GBT: paired-bootstrap p < 0.0001
- Citation invariant: 2200 / 2200 sentences cited (100.0%)

The fallback's lift over the baselines comes from the three-component
weighted reconciliation (0.40 / 0.40 / 0.20) the synthesis agent applies.
The real-LLM path replaces each fallback with a Claude call against the
same prompt template; the architectural lift is expected to be preserved.

## What is NOT in here

- A live connection to DLD / RERA / escrow trustees. The corpus generator
  is a schema-conformant simulator.
- Production-ready NLI faithfulness (the scaffold is in evaluation.py;
  loading DeBERTa-v3 MNLI is left to you).
- Investment advice.

## Likely next steps

1. Wire `corpus.py` to a real DLD Open Data feed (replace
   `generate_corpus` with an ingest function).
2. Run `test_real_llm.py` with your `ANTHROPIC_API_KEY` and confirm the
   citation invariant on Claude Sonnet 4.5 output.
3. Implement `faithfulness_nli` by loading DeBERTa-v3-large MNLI.
4. Add a small user study (protocol is documented in the paper §VII.D).
