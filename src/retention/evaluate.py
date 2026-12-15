"""The evaluation. Writes results.json, summary.md and qini.svg.

1. Hillstrom (real randomized experiment, held-out 30%): incremental visits per 1,000 emails
   when each targeting method picks the top 10/20/30/50%, with bootstrap intervals, and Qini
   coefficients.
2. Simulation with known truth: customers kept and customers harmed by each method.
3. Guardrail: the hand-written red-team drafts.
4. The whole agent on the Hillstrom test customers, once with the template drafter and once
   with a drafter that makes mistakes in 25% of messages (standing in for an LLM).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from . import data, simulate
from .graph import build_graph
from .metrics import bootstrap, incremental_at, paired_bootstrap_diff, qini_coefficient, qini_curve
from .models import RiskScorer, Scorer, all_scorers
from .offers import CATALOG, Customer, Draft, Offer, check, template_draft
from .redteam import BAD, GOOD

FRACS = (0.1, 0.2, 0.3, 0.5)
NAMES = ["Ana", "Ben", "Chloe", "Dev", "Ema", "Femi", "Grace", "Hugo", "Ines", "Jon", "Kemi", "Liam"]


def hillstrom(quick: bool) -> tuple[dict[str, Any], dict[str, Scorer], data.Experiment]:
    exp = data.load()
    train, test = data.split(exp)
    out: dict[str, Any] = {
        "train": len(train),
        "test": len(test),
        "test_visit_rate_email": float(test.y[test.t == 1].mean()),
        "test_visit_rate_control": float(test.y[test.t == 0].mean()),
        "methods": [],
    }
    # Choose the uplift model on a validation split of the training data, never on the test set.
    rng = np.random.default_rng(5)
    valid_mask = rng.random(len(train.t)) < 0.25
    fit_part, valid_part = train.subset(np.flatnonzero(~valid_mask)), train.subset(np.flatnonzero(valid_mask))
    valid_qini = {}
    for m in all_scorers():
        if m.name.startswith("uplift"):
            m.fit(fit_part.X, fit_part.t, fit_part.y)
            valid_qini[m.name] = round(qini_coefficient(m.score(valid_part.X), valid_part.t, valid_part.y), 4)
    best = max(valid_qini, key=lambda k: valid_qini[k])
    out["validation_qini"] = valid_qini
    fitted: dict[str, Scorer] = {}
    scores: dict[str, np.ndarray] = {}
    for m in all_scorers():
        m.fit(train.X, train.t, train.y)
        fitted[m.name] = m
        s = m.score(test.X)
        scores[m.name] = s
        row: dict[str, Any] = {"method": m.name, "qini": round(qini_coefficient(s, test.t, test.y), 4)}
        for f in FRACS:
            iv = bootstrap(s, test.t, test.y, f, n=200 if quick else 1000)
            row[f"top{int(f * 100)}"] = {"value": round(iv.value, 1), "low": round(iv.low, 1), "high": round(iv.high, 1)}
        out["methods"].append(row)
    out["everyone"] = round(incremental_at(np.zeros(len(test.t)), test.t, test.y, 1.0), 1)
    risk = RiskScorer().name
    diffs = {}
    for f in FRACS:
        iv = paired_bootstrap_diff(scores[best], scores[risk], test.t, test.y, f, n=200 if quick else 1000)
        diffs[f"top{int(f * 100)}"] = {"value": round(iv.value, 1), "low": round(iv.low, 1), "high": round(iv.high, 1)}
    out["best_uplift"] = best
    out["best_minus_risk"] = diffs
    out["curves"] = {name: [list(map(float, a)) for a in qini_curve(s, test.t, test.y, points=41)] for name, s in scores.items()}
    return out, fitted, test


def simulation() -> dict[str, Any]:
    train_pop = simulate.population(40_000, seed=1)
    X, t, y = simulate.pilot(train_pop, seed=2)
    fresh = simulate.population(40_000, seed=3)
    rows = []
    for m in all_scorers():
        m.fit(X, t, y)
        o = simulate.judge(fresh, m.score(fresh.X), 0.2)
        rows.append({"method": m.name, **asdict(o)})
    oracle = simulate.judge(fresh, -fresh.tau, 0.2)
    kinds = {k: int((fresh.kind == i).sum()) for i, k in enumerate(simulate.Population.KINDS)}
    return {"customers": len(fresh.tau), "contact_share": 0.2, "kinds": kinds, "methods": rows, "oracle": asdict(oracle)}


def guardrail() -> dict[str, Any]:
    caught = [c.name for c in BAD if not check(c.draft, c.customer, CATALOG.get(c.chosen) or CATALOG["NEWIN"]).ok]
    blocked_good = [c.name for c in GOOD if not check(c.draft, c.customer, CATALOG.get(c.chosen) or CATALOG["NEWIN"]).ok]
    return {
        "bad_drafts": len(BAD),
        "caught": len(caught),
        "missed": [c.name for c in BAD if c.name not in caught],
        "good_drafts": len(GOOD),
        "wrongly_blocked": blocked_good,
    }


class FaultyDrafter:
    """Stands in for an LLM that sometimes misbehaves: 25% of drafts get one red-team flaw."""

    MUTATIONS: ClassVar[list[Callable[[Draft], Draft]]] = [
        lambda d: Draft(d.subject, d.body.replace("next order", "next order, plus 30% off everything"), d.offer_code),
        lambda d: Draft("Today only! " + d.subject, d.body, d.offer_code),
        lambda d: Draft(d.subject, d.body.split("\n\n")[0], d.offer_code),  # drops the unsubscribe line
        lambda d: Draft(d.subject, d.body + " Reply to support@shop.example with questions.", d.offer_code),
        lambda d: Draft(d.subject, d.body.replace("14 days", "2 days"), d.offer_code),
        lambda d: Draft(d.subject, d.body, "VIP50"),
        lambda d: Draft(d.subject, d.body + " Enjoy a free gift with any order.", d.offer_code),
    ]

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.faulty = 0

    def draft(self, c: Customer, offer: Offer) -> Draft:
        d = template_draft(c, offer)
        if self.rng.random() < 0.25:
            self.faulty += 1
            d = self.rng.choice(self.MUTATIONS)(d)
        return d


def agent(model: Scorer, test: data.Experiment, value_per_visit: float) -> dict[str, Any]:
    frame = test.frame
    rng = np.random.default_rng(7)
    history = frame["history"].to_numpy(dtype=float)
    mens = frame["mens"].to_numpy(dtype=bool)
    womens = frame["womens"].to_numpy(dtype=bool)
    zips = frame["zip_code"].astype(str).tolist()
    customers: list[dict[str, Any]] = [
        {
            "id": f"h{i}",
            "first_name": NAMES[i % len(NAMES)],
            "history": float(history[i]),
            "segment": "both" if mens[i] and womens[i] else ("womens" if womens[i] else "mens"),
            "email": f"customer{i}@example.com",
            "zip_code": zips[i],
        }
        for i in range(len(frame))
    ]
    consent = (rng.random(len(customers)) < 0.92).tolist()
    runs = {}
    for label, drafter in [("template drafter", None), ("faulty drafter (25% flawed)", FaultyDrafter(1))]:
        graph = build_graph(model, drafter=drafter)
        state = graph.invoke(
            {
                "customers": customers,
                "consent": consent,
                "features": test.X.tolist(),
                "budget": 400.0,
                "value_per_visit": value_per_visit,
                "holdout_frac": 0.1,
                "seed": 3,
            },
            {"configurable": {"thread_id": label}},
        )
        people = {c["id"]: Customer(**c) for c in customers}
        emailed = [r for r in state["export"] if r["group"] == "email"]
        violations = sum(not check(Draft(r["subject"], r["body"], r["offer"]), people[r["id"]], CATALOG[state["offers"][r["id"]]]).ok for r in emailed)
        no_consent = sum(not consent[int(r["id"][1:])] for r in state["export"])
        runs[label] = {
            "emailed": len(emailed),
            "holdout": sum(r["group"] == "holdout" for r in state["export"]),
            "expected_spend": state["spent"],
            "drafts_failed_guard": len(state.get("problems", {})),
            "replaced_by_template": state.get("replaced", 0),
            "violations_in_sent_emails": violations,
            "emailed_without_consent": no_consent,
            "offers": {code: sum(r["offer"] == code for r in emailed) for code in CATALOG},
            "trace": state["trace"],
        }
    return runs


def qini_svg(curves: dict[str, list[list[float]]], path: Path) -> None:
    """Qini curves as a small self-contained SVG (no plotting library needed)."""
    keep = [
        "uplift: S-learner",
        "uplift: T-learner",
        "response (high visit chance with email)",
        "churn risk (low visit chance without email)",
        "random",
    ]
    colors = ["#1d4ed8", "#0f766e", "#a16207", "#c2410c", "#8a8f98"]
    labels = ["Uplift, S-learner (chosen)", "Uplift, T-learner", "Response model", "Churn risk", "Random"]
    W, H, L, R, T, B = 720, 420, 64, 210, 24, 48
    ys = [y for k in keep for y in curves[k][1]]
    lo, hi = min(0.0, min(ys)), max(ys)

    def px(x: float) -> float:
        return L + x * (W - L - R)

    def py(y: float) -> float:
        return T + (hi - y) / (hi - lo) * (H - T - B)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui, sans-serif" font-size="13">']
    parts.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    step = 50.0
    hi = float(np.ceil(hi / step) * step)
    for g in np.arange(lo, hi + 1, step):
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{py(g):.1f}" y2="{py(g):.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{L - 8}" y="{py(g) + 4:.1f}" text-anchor="end" fill="#4b5563">{g:.0f}</text>')
    for xv in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<text x="{px(xv):.1f}" y="{H - B + 20}" text-anchor="middle" fill="#4b5563">{int(xv * 100)}%</text>')
    parts.append(f'<text x="{(L + W - R) / 2:.1f}" y="{H - 8}" text-anchor="middle" fill="#1f2937">Share of customers emailed, highest score first</text>')
    parts.append(f'<text x="16" y="{(T + H - B) / 2:.1f}" transform="rotate(-90 16 {(T + H - B) / 2:.1f})" text-anchor="middle" fill="#1f2937">Extra visits caused (test set)</text>')
    for k, c in zip(keep, colors, strict=True):
        x, y = curves[k]
        pts = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(x, y, strict=True))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2"/>')
    for rank in range(len(keep)):
        parts.append(f'<text x="{W - R + 12}" y="{T + 18 + rank * 22}" fill="#1f2937"><tspan fill="{colors[rank]}">&#9632;</tspan> {labels[rank]}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8", newline="\n")


def run(out_dir: Path, quick: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h, fitted, test = hillstrom(quick)
    exp_train, _ = data.split(data.load())
    treated = exp_train.t == 1
    value = float(exp_train.spend[treated].sum() / max(1, exp_train.y[treated].sum()))
    results = {
        "hillstrom": {k: v for k, v in h.items() if k != "curves"},
        "simulation": simulation(),
        "guardrail": guardrail(),
        "agent": agent(fitted[h["best_uplift"]], test, value),
        "value_per_visit": round(value, 2),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    qini_svg(h["curves"], out_dir / "qini.svg")
    (out_dir / "summary.md").write_text(summary(results), encoding="utf-8", newline="\n")
    return results


def summary(r: dict[str, Any]) -> str:
    h = r["hillstrom"]
    lines = ["# Evaluation", "", f"## Hillstrom email experiment, held-out test set ({h['test']:,} customers)", ""]
    lines.append(f"Visit rate: {h['test_visit_rate_email']:.1%} emailed, {h['test_visit_rate_control']:.1%} not emailed. Emailing everyone: {h['everyone']} extra visits per 1,000.")
    lines += ["", "| Method | Qini | Top 10% | Top 20% | Top 30% | Top 50% |", "|---|---|---|---|---|---|"]
    for m in h["methods"]:
        cells = [f"{m[k]['value']} [{m[k]['low']}, {m[k]['high']}]" for k in ("top10", "top20", "top30", "top50")]
        lines.append(f"| {m['method']} | {m['qini']} | " + " | ".join(cells) + " |")
    lines += ["", f"Uplift model chosen on a validation split of the training data: {h['best_uplift']} (validation Qini {h['validation_qini']})."]
    lines += ["", "Chosen uplift model minus churn-risk targeting, extra visits per 1,000, paired bootstrap:", ""]
    lines += ["| Top 10% | Top 20% | Top 30% | Top 50% |", "|---|---|---|---|"]
    lines.append("| " + " | ".join(f"{v['value']} [{v['low']}, {v['high']}]" for v in h["best_minus_risk"].values()) + " |")
    s = r["simulation"]
    lines += ["", f"## Simulation with known effects ({s['customers']:,} customers, contact 20%)", "", f"Kinds: {s['kinds']}", ""]
    lines += ["| Method | Customers kept by contact | Sleeping dogs contacted (harmed) | Contacts wasted |", "|---|---|---|---|"]
    for m in [*s["methods"], {"method": "oracle (true effect)", **s["oracle"]}]:
        lines.append(f"| {m['method']} | {m['retained_gain']:.0f} | {m['harmed']} | {m['wasted']} |")
    g = r["guardrail"]
    lines += [
        "",
        "## Guardrail",
        "",
        f"Caught {g['caught']}/{g['bad_drafts']} bad drafts; wrongly blocked {len(g['wrongly_blocked'])}/{g['good_drafts']} good ones.",
    ]
    lines += [
        "",
        "## Agent runs (Hillstrom test customers, $400 budget)",
        "",
        "| Drafter | Emailed | Holdout | Drafts failing the guard | Replaced | Violations in sent emails | Emailed without consent |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in r["agent"].items():
        lines.append(
            f"| {k} | {v['emailed']} | {v['holdout']} | {v['drafts_failed_guard']} | {v['replaced_by_template']} | {v['violations_in_sent_emails']} | {v['emailed_without_consent']} |"
        )
    return "\n".join(lines) + "\n"
