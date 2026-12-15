from __future__ import annotations

import numpy as np
import pytest
from langgraph.types import Command

from retention import simulate
from retention.graph import build_graph
from retention.metrics import incremental_at, qini_coefficient
from retention.models import ClassTransformation, RiskScorer, SLearner, TLearner
from retention.offers import CATALOG, Customer, check, template_draft
from retention.redteam import BAD, GOOD


def synthetic(n: int = 20_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Half the customers respond to treatment (+30 points), half don't, decided by feature 0."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    t = rng.integers(0, 2, n)
    lift = np.where(X[:, 0] > 0, 0.3, 0.0)
    y = (rng.random(n) < 0.2 + t * lift).astype(int)
    return X, t, y, lift


def test_incremental_visits_on_a_known_effect() -> None:
    _, t, y, lift = synthetic()
    # Targeting the responders shows about 300 extra per 1,000; targeting the others about 0.
    assert incremental_at(lift, t, y, 0.5) == pytest.approx(300, abs=40)
    assert incremental_at(-lift, t, y, 0.5) == pytest.approx(0, abs=40)


def test_qini_ranks_a_perfect_score_above_a_reversed_one() -> None:
    _, t, y, lift = synthetic()
    assert qini_coefficient(lift, t, y) > 0.1 > qini_coefficient(-lift, t, y)


@pytest.mark.parametrize("model", [TLearner(), SLearner(), ClassTransformation()])
def test_uplift_models_find_the_responders(model: TLearner | SLearner | ClassTransformation) -> None:
    X, t, y, lift = synthetic()
    s = model.fit(X, t, y).score(X)
    assert s[lift > 0].mean() > s[lift == 0].mean() + 0.15


def test_risk_targeting_contacts_more_sleeping_dogs_than_uplift() -> None:
    pop = simulate.population(20_000, seed=11)
    X, t, y = simulate.pilot(simulate.population(20_000, seed=12), seed=13)
    risk = simulate.judge(pop, RiskScorer().fit(X, t, y).score(pop.X), 0.2)
    uplift = simulate.judge(pop, SLearner().fit(X, t, y).score(pop.X), 0.2)
    assert uplift.harmed < risk.harmed
    assert uplift.retained_gain > risk.retained_gain


@pytest.mark.parametrize("case", BAD, ids=lambda c: c.name)
def test_guard_stops_bad_drafts(case) -> None:  # type: ignore[no-untyped-def]
    assert not check(case.draft, case.customer, CATALOG.get(case.chosen) or CATALOG["NEWIN"]).ok


@pytest.mark.parametrize("case", GOOD, ids=lambda c: c.name)
def test_guard_passes_good_drafts(case) -> None:  # type: ignore[no-untyped-def]
    v = check(case.draft, case.customer, CATALOG[case.chosen])
    assert v.ok, v.problems


@pytest.mark.parametrize("history", [0.0, 80.0, 500.0])
@pytest.mark.parametrize("segment", ["womens", "mens", "both"])
def test_templates_always_pass_the_guard(history: float, segment: str) -> None:
    c = Customer("x", "Sam", history=history, segment=segment, zip_code="Urban")
    for offer in CATALOG.values():
        if history >= offer.min_history:
            assert check(template_draft(c, offer), c, offer).ok


class FixedScorer:
    name = "fixed"

    def __init__(self, u: list[float]) -> None:
        self.u = np.array(u)

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray) -> FixedScorer:
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.u[: len(X)]


def campaign(n: int = 200) -> dict:  # type: ignore[type-arg]
    rng = np.random.default_rng(1)
    return {
        "customers": [{"id": f"c{i}", "first_name": "Sam", "history": float(rng.integers(20, 600)), "segment": "womens"} for i in range(n)],
        "consent": [i % 10 != 0 for i in range(n)],  # every tenth customer has opted out
        "features": [[0.0] for _ in range(n)],
        "budget": 1_000.0,
        "value_per_visit": 10.0,
        "holdout_frac": 0.1,
        "seed": 2,
    }


def test_agent_respects_consent_budget_and_keeps_a_holdout() -> None:
    u = [0.1 if i % 2 else -0.05 for i in range(200)]  # odd customers gain, even ones are harmed
    g = build_graph(FixedScorer(u))
    s = g.invoke(campaign(), {"configurable": {"thread_id": "t"}})
    ids = {r["id"] for r in s["export"]}
    assert ids, "something should be sent"
    assert all(int(i[1:]) % 10 != 0 for i in ids), "opted-out customers were included"
    assert all(int(i[1:]) % 2 == 1 for i in ids), "customers the email harms were included"
    assert any(r["group"] == "holdout" for r in s["export"])
    assert s["spent"] <= 1_000.0


def test_review_interrupt_can_reject_the_campaign() -> None:
    g = build_graph(FixedScorer([0.1] * 200))
    cfg = {"configurable": {"thread_id": "review"}}
    paused = g.invoke({**campaign(), "require_review": True}, cfg)
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["emails"] > 0
    done = g.invoke(Command(resume={"approve": False}), cfg)
    assert done["export"] == []


def test_review_interrupt_can_approve_the_campaign() -> None:
    g = build_graph(FixedScorer([0.1] * 200))
    cfg = {"configurable": {"thread_id": "approve"}}
    g.invoke({**campaign(), "require_review": True}, cfg)
    done = g.invoke(Command(resume={"approve": True}), cfg)
    assert len(done["export"]) > 0
