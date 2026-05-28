"""Real-LLM smoke test.

Skipped when ANTHROPIC_API_KEY is not set. When set, it runs one project
through the real Claude Sonnet model and validates that the returned
JSON satisfies the shared schema and the citation invariant.

Run with:
    pytest tests/test_real_llm.py -v
or directly:
    python tests/test_real_llm.py
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from dubai_risk.corpus import generate_corpus
from dubai_risk.llm import AnthropicClient, LLMConfig, is_api_key_set
from dubai_risk.orchestrator import Orchestrator
from dubai_risk.schema import PartialAssessment, UnifiedNarrative


def test_real_llm_one_project():
    if not is_api_key_set():
        try:
            import pytest
            pytest.skip("ANTHROPIC_API_KEY not set; skipping real-LLM test.")
        except ImportError:
            print("ANTHROPIC_API_KEY not set; skipping real-LLM test.")
            return
    df = generate_corpus(n=1, seed=99)
    row = df.iloc[0]
    llm = AnthropicClient(LLMConfig(model="claude-sonnet-4-5", temperature=0.0))
    orch = Orchestrator(llm=llm)
    narrative, dt = orch.assess(row)
    assert isinstance(narrative, UnifiedNarrative)
    assert 0 <= narrative.unified_risk <= 100
    assert len(narrative.partials) == 3
    for p in narrative.partials:
        assert isinstance(p, PartialAssessment)
    for s in narrative.sentences:
        assert s.citations, f"Uncited sentence from real LLM: {s.text!r}"
    print(f"Real-LLM run OK: R={narrative.unified_risk:.1f} in {dt:.2f}s, "
          f"{len(narrative.sentences)} sentences emitted, all cited.")


if __name__ == "__main__":
    test_real_llm_one_project()
    print("OK real_llm")
