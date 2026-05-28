"""Non-LLM baselines: logistic regression and gradient-boosted trees.

Both are trained on the structured signals the agents derive (on-time-
delivery ratio, escrow ratios and slope, market percentile, absorption,
yield, supply pipeline). They produce a ranking score; they cannot produce
a narrative and therefore cannot satisfy the citation invariant.

These exist to give a ceiling/floor reading on the score-only task and
as ensemble components a deployed system can combine with the LLM-based
narrative.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold


FEATURE_COLS = [
    "developer_on_time_delivery_ratio",
    "developer_cancellation_rate",
    "developer_n_projects",
    "escrow_construction_completion",
    "escrow_construction_slope_pct_per_month",
    "escrow_construction_slope_sd",
    "escrow_disbursement_to_collection",
    "escrow_milestone_coverage",
    "market_price_psf_percentile",
    "market_absorption_rate_90d",
    "market_rental_yield_pct",
    "market_supply_pipeline_units",
]


@dataclass
class BaselineResult:
    name: str
    predictions: np.ndarray  # continuous risk-rank score in [0, 100]
    fit_time: float
    inference_time: float


from sklearn.base import clone

def _cv_predict(estimator, X: np.ndarray, y: np.ndarray, n_splits: int = 5):
    """Return out-of-fold predictions on the original index order."""
    preds = np.zeros_like(y, dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tr, te in kf.split(X):
        clf = clone(estimator)
        clf.fit(X[tr], y[tr])
        # Expected risk class as a continuous score.
        proba = clf.predict_proba(X[te])
        class_scores = np.arange(1, proba.shape[1] + 1).astype(float)
        preds[te] = (proba * class_scores).sum(axis=1)
    # Map to 0..100 by linear scaling against the class range.
    span = class_scores.max() - class_scores.min()
    return (preds - class_scores.min()) / span * 100.0


def run_logistic_regression(df: pd.DataFrame) -> BaselineResult:
    import time
    X = df[FEATURE_COLS].to_numpy()
    y = df["expert_risk_label"].to_numpy()
    est = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=5000))])
    t0 = time.perf_counter()
    preds = _cv_predict(est, X, y)
    elapsed = time.perf_counter() - t0
    return BaselineResult(
        name="logistic_regression",
        predictions=preds,
        fit_time=elapsed,
        inference_time=elapsed / max(1, len(df)),
    )


def run_gradient_boosted_trees(df: pd.DataFrame) -> BaselineResult:
    import time
    X = df[FEATURE_COLS].to_numpy()
    y = df["expert_risk_label"].to_numpy()
    est = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0,
    )
    t0 = time.perf_counter()
    preds = _cv_predict(est, X, y)
    elapsed = time.perf_counter() - t0
    return BaselineResult(
        name="gradient_boosted_trees",
        predictions=preds,
        fit_time=elapsed,
        inference_time=elapsed / max(1, len(df)),
    )
