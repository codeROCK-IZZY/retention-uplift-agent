"""The campaign agent as a LangGraph state machine.

    score -> select -> draft -> guard -> review -> export
                                  \\-- failing drafts are replaced by the template --/

score   uplift model: how much the email changes each customer's chance of coming back
select  spend the budget where expected value beats the offer's cost; skip customers without
        marketing consent; hold back a random 10% of the chosen as a control group, so the
        campaign's real effect can be measured afterwards
draft   template or Claude (LangChain structured output); output is untrusted
guard   offers.check: catalog, eligibility, amounts, deadlines, urgency, PII, unsubscribe
review  optional LangGraph interrupt: a person sees the summary and approves or rejects
export  the send list and the holdout list
"""

from __future__ import annotations

import operator
from dataclasses import asdict
from typing import Annotated, Any, TypedDict

import numpy as np
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .models import Scorer
from .offers import CATALOG, Customer, Draft, Drafter, TemplateDrafter, check, choose_offer, template_draft

EMAIL_COST = 0.05  # dollars per email sent, besides the offer
# Share of emailed customers who redeem the offer. Redemptions include people who would have
# bought anyway, so cost is not proportional to uplift. An assumption; set it from past campaigns.
REDEMPTION_RATE = 0.15


class CampaignState(TypedDict, total=False):
    customers: list[dict[str, Any]]
    consent: list[bool]
    features: list[list[float]]
    budget: float
    value_per_visit: float
    redemption_rate: float
    holdout_frac: float
    seed: int
    require_review: bool
    uplift: list[float]
    send: list[str]
    holdout: list[str]
    offers: dict[str, str]
    drafts: dict[str, dict[str, str]]
    problems: dict[str, list[str]]
    replaced: int
    spent: float
    approved: bool
    export: list[dict[str, str]]
    trace: Annotated[list[str], operator.add]


def build_graph(model: Scorer, drafter: Drafter | None = None, checkpointer: Any | None = None) -> Any:
    drafter = drafter or TemplateDrafter()

    def by_id(s: CampaignState) -> dict[str, Customer]:
        return {c["id"]: Customer(**c) for c in s["customers"]}

    def score(s: CampaignState) -> CampaignState:
        u = model.score(np.asarray(s["features"], dtype=float))
        return {"uplift": u.tolist(), "trace": [f"score: {len(u)} customers, mean uplift {u.mean():+.4f}"]}

    def select(s: CampaignState) -> CampaignState:
        customers = [Customer(**c) for c in s["customers"]]
        value = s.get("value_per_visit", 5.0)
        rows = []
        for c, u, ok in zip(customers, s["uplift"], s["consent"], strict=True):
            if not ok:
                continue
            # The offer the uplift suggests, or the plain email if that offer would not pay for itself.
            for offer in dict.fromkeys([choose_offer(c, u), CATALOG["NEWIN"]]):
                cost = offer.cost * s.get("redemption_rate", REDEMPTION_RATE) + EMAIL_COST
                net = u * value - cost
                if net > 0:
                    rows.append((net, c.id, offer.code, cost))
                    break
        rows.sort(reverse=True)
        chosen, offers, spent = [], {}, 0.0
        for _net, cid, code, cost in rows:
            if spent + cost > s["budget"]:
                break
            chosen.append(cid)
            offers[cid] = code
            spent += cost
        rng = np.random.default_rng(s.get("seed", 0))
        mask = rng.random(len(chosen)) < s.get("holdout_frac", 0.1)
        holdout = [cid for cid, m in zip(chosen, mask, strict=True) if m]
        send = [cid for cid, m in zip(chosen, mask, strict=True) if not m]
        return {
            "send": send,
            "holdout": holdout,
            "offers": offers,
            "spent": round(spent, 2),
            "trace": [f"select: {len(send)} to email, {len(holdout)} held out, {len(rows)} worth emailing, expected spend ${spent:,.2f}"],
        }

    def draft(s: CampaignState) -> CampaignState:
        people = by_id(s)
        drafts = {}
        for cid in s["send"]:
            d = drafter.draft(people[cid], CATALOG[s["offers"][cid]])
            drafts[cid] = {"subject": d.subject, "body": d.body, "offer_code": d.offer_code}
        return {"drafts": drafts, "trace": [f"draft: {len(drafts)} messages"]}

    def guard(s: CampaignState) -> CampaignState:
        people = by_id(s)
        drafts = dict(s["drafts"])
        problems: dict[str, list[str]] = {}
        replaced = 0
        for cid, d in s["drafts"].items():
            offer = CATALOG[s["offers"][cid]]
            v = check(Draft(**d), people[cid], offer)
            if v.ok:
                continue
            problems[cid] = v.problems
            fallback = template_draft(people[cid], offer)
            if check(fallback, people[cid], offer).ok:
                drafts[cid] = asdict(fallback)
                replaced += 1
            else:
                del drafts[cid]
        return {
            "drafts": drafts,
            "problems": problems,
            "replaced": replaced,
            "trace": [f"guard: {len(problems)} drafts failed, {replaced} replaced by the template"],
        }

    def review(s: CampaignState) -> CampaignState:
        if not s.get("require_review"):
            return {"approved": True}
        decision = interrupt(
            {
                "emails": len(s["drafts"]),
                "holdout": len(s["holdout"]),
                "expected_spend": s["spent"],
                "failed_drafts": len(s.get("problems", {})),
                "sample": next(iter(s["drafts"].values()), None),
            }
        )
        approved = bool(decision.get("approve")) if isinstance(decision, dict) else bool(decision)
        return {"approved": approved, "trace": [f"review: {'approved' if approved else 'rejected'}"]}

    def export(s: CampaignState) -> CampaignState:
        if not s.get("approved"):
            return {"export": [], "trace": ["export: nothing sent"]}
        rows = [{"id": cid, "group": "email", "offer": d["offer_code"], "subject": d["subject"], "body": d["body"]} for cid, d in s["drafts"].items()]
        rows += [{"id": cid, "group": "holdout", "offer": "", "subject": "", "body": ""} for cid in s["holdout"]]
        return {"export": rows, "trace": [f"export: {len(rows)} rows"]}

    g = StateGraph(CampaignState)
    for name, fn in [("score", score), ("select", select), ("draft", draft), ("guard", guard), ("review", review), ("export", export)]:
        g.add_node(name, fn)
    g.add_edge(START, "score")
    for a, b in [("score", "select"), ("select", "draft"), ("draft", "guard"), ("guard", "review"), ("review", "export")]:
        g.add_edge(a, b)
    g.add_edge("export", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
