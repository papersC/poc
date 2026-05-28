"""Evaluation metrics: Spearman ρ with bootstrap CI, calibration curve,
paired-bootstrap significance test, NLI-based faithfulness scaffold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.stats import spearmanr


@dataclass
class CI:
    point: float
    lo: float
    hi: float

    def fmt(self, ndigits: int = 3) -> str:
        return f"{self.point:.{ndigits}f} (95% CI [{self.lo:.{ndigits}f}, {self.hi:.{ndigits}f}])"


def spearman_with_ci(
    predicted: np.ndarray,
    expert: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 0,
) -> CI:
    """Stratified bootstrap CI on the project axis."""
    predicted = np.asarray(predicted, dtype=float)
    expert = np.asarray(expert, dtype=float)
    n = len(predicted)
    rng = np.random.default_rng(seed)
    point = float(spearmanr(predicted, expert).statistic)
    samples = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        samples[i] = spearmanr(predicted[idx], expert[idx]).statistic
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return CI(point=point, lo=float(lo), hi=float(hi))


def paired_bootstrap_pvalue(
    a: np.ndarray,
    b: np.ndarray,
    expert: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 0,
) -> float:
    """Two-sided paired bootstrap p-value for ρ(a, expert) > ρ(b, expert)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    expert = np.asarray(expert, dtype=float)
    n = len(expert)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        ra = spearmanr(a[idx], expert[idx]).statistic
        rb = spearmanr(b[idx], expert[idx]).statistic
        diffs[i] = ra - rb
    # Two-sided test centred on observed difference.
    observed = spearmanr(a, expert).statistic - spearmanr(b, expert).statistic
    # Null: diffs centred at zero.
    centred = diffs - diffs.mean()
    p = float((np.abs(centred) >= abs(observed)).mean())
    return p


def calibration_curve(
    predicted: np.ndarray, expert: np.ndarray, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Predicted-decile vs. mean expert rank within the decile."""
    predicted = np.asarray(predicted, dtype=float)
    expert = np.asarray(expert, dtype=float)
    bins = np.quantile(predicted, np.linspace(0, 1, n_bins + 1))
    bins[-1] += 1e-9
    idx = np.clip(np.digitize(predicted, bins) - 1, 0, n_bins - 1)
    xs = np.arange(1, n_bins + 1)
    ys = np.array([expert[idx == k].mean() if (idx == k).any() else np.nan
                   for k in range(n_bins)])
    return xs, ys


@dataclass
class FaithfulnessResult:
    n_sentences: int
    n_entailed: int

    @property
    def fraction(self) -> float:
        return self.n_entailed / max(1, self.n_sentences)


def faithfulness_structural(narratives: Iterable) -> FaithfulnessResult:
    """Structural faithfulness: every sentence carries at least one valid
    citation. This is the audit the schema already enforces; for the real
    NLI-based faithfulness see `faithfulness_nli` below.
    """
    n_sent = 0
    n_ent = 0
    for narr in narratives:
        for s in narr.sentences:
            n_sent += 1
            if s.citations:
                n_ent += 1
    return FaithfulnessResult(n_sentences=n_sent, n_entailed=n_ent)


def faithfulness_nli(narratives, classifier=None):  # pragma: no cover
    """Sentence-level NLI faithfulness against the cited evidence span.

    Requires a DeBERTa-v3-large MNLI classifier. The scaffold is provided
    so the call site is stable; the loader is not wired here because the
    classifier is downloaded at first use and is out of scope of the
    offline-runnable path.
    """
    if classifier is None:
        raise NotImplementedError(
            "Pass a HuggingFace NLI classifier instance to use this entry "
            "point; see README."
        )
    n_sent = 0
    n_ent = 0
    for narr in narratives:
        for s in narr.sentences:
            n_sent += 1
            evidence = " ".join(c.snippet or "" for c in s.citations)
            out = classifier(
                {"premise": evidence, "hypothesis": s.text}
            )
            label = (out[0]["label"] if isinstance(out, list) else out["label"]).lower()
            if "entail" in label:
                n_ent += 1
    return FaithfulnessResult(n_sentences=n_sent, n_entailed=n_ent)
