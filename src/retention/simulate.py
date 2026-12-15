"""A subscription business where the truth is known.

The Hillstrom data is a real experiment, but nobody knows each customer's true response to the
email, so it can only say how many visits a targeting policy gained on average. A simulation
can say who was helped and who was harmed. Customers come in four kinds, the standard uplift
segmentation:

- persuadables: churn less if contacted;
- sure things: rarely churn, contact changes nothing;
- lost causes: churn whatever you do;
- sleeping dogs: churn more if contacted. These are customers on an auto-renewing plan they
  barely use, and the "we miss you" email reminds them they are paying for it.

The kind is never observed. It shows up only through features (tenure, usage, support
tickets, auto-renew, discount history), as it would in a real customer table. Policies are
trained on a randomized pilot and judged on a fresh population by their true effect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Population:
    X: np.ndarray
    p0: np.ndarray  # true churn probability without contact
    tau: np.ndarray  # true change in churn probability from contact (negative = helps)
    kind: np.ndarray  # 0 persuadable, 1 sure thing, 2 lost cause, 3 sleeping dog

    KINDS = ("persuadable", "sure thing", "lost cause", "sleeping dog")


def population(n: int, seed: int) -> Population:
    rng = np.random.default_rng(seed)
    tenure = rng.gamma(2.0, 12.0, n)  # months
    usage = rng.beta(2, 3, n)  # share of days active
    tickets = rng.poisson(0.6, n)
    autorenew = rng.random(n) < 0.55
    discounts = rng.poisson(0.8, n)
    noise = rng.normal(0, 1, n)

    # Kinds follow the features, with overlap, so they can be learned but not read off.
    logits = np.column_stack(
        [
            0.8 * tickets + 1.2 * discounts / 2 - 0.02 * tenure + 0.3 * noise,  # persuadable: unhappy but deal-responsive
            3.0 * usage + 0.04 * tenure - 0.5 * tickets,  # sure thing: engaged, long-tenured
            1.2 * tickets - 3.0 * usage - 0.8 * discounts / 2 + 0.6,  # lost cause: disengaged and fed up
            2.2 * autorenew - 4.0 * usage + 0.3 * noise - 0.2,  # sleeping dog: auto-renewing, barely used
        ]
    )
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    kind = np.array([rng.choice(4, p=row) for row in p])

    base = np.select([kind == 0, kind == 1, kind == 2, kind == 3], [0.35, 0.05, 0.75, 0.20])
    p0 = np.clip(base + rng.normal(0, 0.05, n), 0.01, 0.97)
    effect = np.select([kind == 0, kind == 1, kind == 2, kind == 3], [-0.20, 0.0, -0.02, 0.15])
    tau = np.clip(effect + rng.normal(0, 0.03, n), -p0, 0.99 - p0)
    X = np.column_stack([tenure, usage, tickets, autorenew.astype(float), discounts])
    return Population(X=X, p0=p0, tau=tau, kind=kind)


def pilot(pop: Population, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A randomized pilot: half contacted at random. Returns X, t, and y = 1 if the customer
    stayed (so models trained on it predict retention, and uplift is retention gained)."""
    rng = np.random.default_rng(seed)
    t = (rng.random(len(pop.p0)) < 0.5).astype(int)
    churn_p = pop.p0 + t * pop.tau
    y = (rng.random(len(t)) >= churn_p).astype(int)
    return pop.X, t, y


@dataclass(frozen=True)
class PolicyOutcome:
    contacted: int
    retained_gain: float  # expected customers kept because of contact (true effect)
    harmed: int  # sleeping dogs contacted
    wasted: int  # sure things and lost causes contacted


def judge(pop: Population, score: np.ndarray, frac: float) -> PolicyOutcome:
    n = round(frac * len(score))
    top = np.argsort(-score, kind="stable")[:n]
    k = pop.kind[top]
    return PolicyOutcome(
        contacted=n,
        retained_gain=float(-pop.tau[top].sum()),
        harmed=int((k == 3).sum()),
        wasted=int(((k == 1) | (k == 2)).sum()),
    )
