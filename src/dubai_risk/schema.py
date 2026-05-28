"""Shared evidence schema.

Every inter-agent message uses these models. The synthesis agent validates
incoming partial assessments against `PartialAssessment` before reconciling.

The citation invariant is enforced by the `UnifiedNarrative.assert_cited`
method, which is called before any narrative is released to the user.
"""
from __future__ import annotations

from typing import List, Optional, Literal
from pydantic import BaseModel, Field, field_validator


AgentName = Literal["DHA", "ESA", "MSA", "NSA"]


class Citation(BaseModel):
    """A pointer back to the regulator-curated or peer-reviewed evidence."""
    source_uri: str = Field(
        ...,
        description=(
            "A URI that resolves to the source document. For DLD/RERA data this "
            "is typically a DLD record identifier; for academic references it "
            "is a DOI."
        ),
    )
    agent: AgentName
    snippet: Optional[str] = Field(
        None,
        description="Short verbatim quote from the source supporting the claim.",
    )


class Fact(BaseModel):
    """An atomic, citation-bearing assertion."""
    statement: str
    citations: List[Citation] = Field(default_factory=list)

    @field_validator("citations")
    @classmethod
    def at_least_one_citation(cls, v: List[Citation]) -> List[Citation]:
        if not v:
            raise ValueError("Every fact must carry at least one citation.")
        return v


class Signal(BaseModel):
    """A named numeric feature derived from the evidence."""
    name: str
    value: float
    unit: Optional[str] = None
    confidence_low: Optional[float] = None
    confidence_high: Optional[float] = None


class PartialAssessment(BaseModel):
    """Output of one specialist agent.

    `partial_risk` is the sub-score on the 0..100 risk scale described in
    the paper, with a textual rationale that must be supported by the
    accompanying facts and signals.
    """
    agent: AgentName
    facts: List[Fact]
    signals: List[Signal]
    partial_risk: float = Field(..., ge=0.0, le=100.0)
    risk_ci_low: float = Field(..., ge=0.0, le=100.0)
    risk_ci_high: float = Field(..., ge=0.0, le=100.0)
    rationale: str

    @field_validator("risk_ci_high")
    @classmethod
    def ci_ordered(cls, v: float, info) -> float:
        low = info.data.get("risk_ci_low")
        if low is not None and v < low:
            raise ValueError("risk_ci_high must be >= risk_ci_low.")
        return v


class UnifiedNarrative(BaseModel):
    """Final output of the synthesis agent."""
    project_id: str
    unified_risk: float = Field(..., ge=0.0, le=100.0)
    risk_ci_low: float = Field(..., ge=0.0, le=100.0)
    risk_ci_high: float = Field(..., ge=0.0, le=100.0)
    sentences: List["NarrativeSentence"]
    partials: List[PartialAssessment]

    def assert_cited(self) -> None:
        """Enforce the citation invariant CI from the paper.

        Every sentence in the narrative must carry at least one citation,
        and every citation must resolve to a fact emitted by one of the
        specialist agents.
        """
        fact_uris = {
            c.source_uri
            for p in self.partials
            for f in p.facts
            for c in f.citations
        }
        for s in self.sentences:
            if not s.citations:
                raise ValueError(
                    f"Citation invariant violated: sentence {s.text!r} "
                    "has no citation."
                )
            for c in s.citations:
                if c.source_uri not in fact_uris:
                    raise ValueError(
                        f"Citation invariant violated: source {c.source_uri} "
                        "is not anchored to an agent-emitted fact."
                    )


class NarrativeSentence(BaseModel):
    section: Literal[
        "Project Snapshot",
        "Developer Track Record",
        "Escrow and Construction Progress",
        "Market Environment",
        "Bottom Line",
    ]
    text: str
    citations: List[Citation]


UnifiedNarrative.model_rebuild()
