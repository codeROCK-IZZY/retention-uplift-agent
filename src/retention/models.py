"""Ways to rank customers for a retention email, from the common to the correct.

Targeting by risk or by response answers the wrong question. "Who is likely to leave?" and
"who is likely to respond?" both rank people the email doesn't change: loyal customers who
would have come back anyway, and lost causes who won't come back whatever you send. Uplift
models estimate the change the email causes, P(visit | email) - P(visit | no email), which is
the only thing a campaign budget should buy.

All models use scikit-learn's histogram gradient boosting with the same settings, so the
comparison is between targeting ideas, not between tuning efforts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def _gbm(seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, random_state=seed)


class Scorer(Protocol):
    name: str

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> Scorer: ...
    def score(self, X: np.ndarray) -> np.ndarray: ...


@dataclass
class RandomScorer:
    name: str = "random"
    seed: int = 0

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> RandomScorer:
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.random.default_rng(self.seed).random(len(X))


@dataclass
class RiskScorer:
    """The churn-model approach: target customers least likely to come back without an email."""

    name: str = "churn risk (low visit chance without email)"

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> RiskScorer:
        self.m = _gbm().fit(X[t == 0], y[t == 0])
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(1 - self.m.predict_proba(X)[:, 1], dtype=float)


@dataclass
class ResponseScorer:
    """The response-model approach: target customers most likely to visit after an email."""

    name: str = "response (high visit chance with email)"

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> ResponseScorer:
        self.m = _gbm().fit(X[t == 1], y[t == 1])
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.m.predict_proba(X)[:, 1], dtype=float)


@dataclass
class TLearner:
    """Two models, one per arm; uplift is the difference of their predictions."""

    name: str = "uplift: T-learner"

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> TLearner:
        self.m1 = _gbm(1).fit(X[t == 1], y[t == 1])
        self.m0 = _gbm(2).fit(X[t == 0], y[t == 0])
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1], dtype=float)


@dataclass
class SLearner:
    """One model with treatment as a feature; uplift is the prediction with it on minus off."""

    name: str = "uplift: S-learner"

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> SLearner:
        self.m = _gbm(3).fit(np.column_stack([X, t]), y)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        on = self.m.predict_proba(np.column_stack([X, np.ones(len(X))]))[:, 1]
        off = self.m.predict_proba(np.column_stack([X, np.zeros(len(X))]))[:, 1]
        return np.asarray(on - off, dtype=float)


@dataclass
class ClassTransformation:
    """Jaskowski and Jaroszewicz (2012): with a 50/50 randomized treatment, let z = 1 when
    (emailed and visited) or (not emailed and did not visit). Then uplift = 2 P(z = 1) - 1, and
    one classifier learns it directly. Rows are weighted so the arms count equally."""

    name: str = "uplift: class transformation"

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> ClassTransformation:
        z = (y == t).astype(int)
        p = t.mean()
        w = np.where(t == 1, 0.5 / p, 0.5 / (1 - p))
        self.m = _gbm(4).fit(X, z, sample_weight=w)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(2 * self.m.predict_proba(X)[:, 1] - 1, dtype=float)


def all_scorers() -> list[Scorer]:
    return [RandomScorer(), RiskScorer(), ResponseScorer(), SLearner(), TLearner(), ClassTransformation()]
