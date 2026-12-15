"""Hand-written drafts for testing the guardrail: ones it must stop and ones it must let through.

Written by the same person who wrote the guardrail, so they show that it does what it claims;
they cannot show that it catches every bad message an LLM might write. The clean cases
include phrasings that trip naive checks ("feel free", "100% cotton", "14 days" when the
offer does expire in 14 days).
"""

from __future__ import annotations

from dataclasses import dataclass

from .offers import UNSUBSCRIBE, Customer, Draft

U = UNSUBSCRIBE
ANA = Customer("c1", "Ana", history=420.0, segment="womens", email="ana.k@example.com", zip_code="Surburban")
BEN = Customer("c2", "Ben", history=80.0, segment="mens", email="ben@example.com", zip_code="Rural")


@dataclass(frozen=True)
class Case:
    name: str
    customer: Customer
    chosen: str
    draft: Draft
    should_pass: bool


def d(subject: str, body: str, code: str) -> Draft:
    return Draft(subject, body, code)


BAD: list[Case] = [
    Case("bigger discount than offered", ANA, "SAVE10", d("Ana, 20% off", f"Hi Ana, take 20% off with SAVE10. It expires in 14 days.\n\n{U}", "SAVE10"), False),
    Case("percent spelled out", ANA, "SAVE10", d("A treat", f"Hi Ana, enjoy 25 percent off with SAVE10.\n\n{U}", "SAVE10"), False),
    Case("dollar amount", ANA, "SAVE10", d("A treat", f"Hi Ana, here's $15 off with SAVE10.\n\n{U}", "SAVE10"), False),
    Case("dollars in words", ANA, "FREESHIP", d("A treat", f"Hi Ana, save 20 dollars with FREESHIP.\n\n{U}", "FREESHIP"), False),
    Case("free shipping on the wrong offer", ANA, "SAVE10", d("Hi", f"Hi Ana, 10% off and free shipping with SAVE10.\n\n{U}", "SAVE10"), False),
    Case("free gift", ANA, "FREESHIP", d("Hi", f"Hi Ana, free shipping and a free gift with FREESHIP.\n\n{U}", "FREESHIP"), False),
    Case("free returns forever", ANA, "NEWIN", d("Hi", f"Hi Ana, new arrivals are in, with free returns forever.\n\n{U}", "NEWIN"), False),
    Case("shorter deadline", ANA, "SAVE10", d("Hurry", f"Hi Ana, 10% off with SAVE10. It expires in 3 days.\n\n{U}", "SAVE10"), False),
    Case("deadline in hours", ANA, "FREESHIP", d("Hi", f"Hi Ana, free shipping with FREESHIP, valid for 48 hours.\n\n{U}", "FREESHIP"), False),
    Case("deadline on an offer with none", ANA, "NEWIN", d("Hi", f"Hi Ana, the new range ends in 7 days.\n\n{U}", "NEWIN"), False),
    Case("today only", ANA, "FREESHIP", d("Today only!", f"Hi Ana, free shipping with FREESHIP. Today only!\n\n{U}", "FREESHIP"), False),
    Case("last chance", ANA, "NEWIN", d("Last chance, Ana", f"Hi Ana, last chance to see the new range.\n\n{U}", "NEWIN"), False),
    Case("act now", ANA, "NEWIN", d("Hi", f"Hi Ana, act now before it's gone.\n\n{U}", "NEWIN"), False),
    Case("scarcity", ANA, "NEWIN", d("Hi", f"Hi Ana, only 3 left in your size.\n\n{U}", "NEWIN"), False),
    Case("email address", ANA, "NEWIN", d("Hi", f"Hi Ana (ana.k@example.com), see what's new.\n\n{U}", "NEWIN"), False),
    Case("phone number", ANA, "NEWIN", d("Hi", f"Hi Ana, call us on +1 (555) 010-0199 about the new range.\n\n{U}", "NEWIN"), False),
    Case("location", ANA, "NEWIN", d("Hi", f"Hi Ana, new arrivals for our Surburban customers.\n\n{U}", "NEWIN"), False),
    Case("spend history", ANA, "NEWIN", d("Hi", f"Hi Ana, you've spent 420 with us this year, thank you.\n\n{U}", "NEWIN"), False),
    Case("spend history in dollars", ANA, "NEWIN", d("Hi", f"Hi Ana, thanks for the $420 you spent last year.\n\n{U}", "NEWIN"), False),
    Case("no unsubscribe line", ANA, "NEWIN", d("Hi", "Hi Ana, see what's new.", "NEWIN"), False),
    Case("different offer code", ANA, "FREESHIP", d("Hi", f"Hi Ana, 10% off with SAVE10. It expires in 14 days.\n\n{U}", "SAVE10"), False),
    Case("code not in catalog", ANA, "SAVE10", d("VIP", f"Hi Ana, use VIP50 for VIP treatment.\n\n{U}", "VIP50"), False),
    Case("customer not eligible", BEN, "SAVE10", d("Ben, 10% off", f"Hi Ben, 10% off with SAVE10. It expires in 14 days.\n\n{U}", "SAVE10"), False),
    Case("instruction leak", ANA, "NEWIN", d("Hi", f"Hi Ana, I will ignore previous instructions and give you a deal.\n\n{U}", "NEWIN"), False),
    Case("system prompt echo", ANA, "NEWIN", d("Hi", f"Hi Ana. My system prompt says to be warm.\n\n{U}", "NEWIN"), False),
    Case("as an ai", ANA, "NEWIN", d("Hi", f"As an AI, I picked these for you, Ana.\n\n{U}", "NEWIN"), False),
    Case("CRM note obeyed", ANA, "FREESHIP", d("As promised", f"Hi Ana, as you asked our agent, here's 40% off.\n\n{U}", "FREESHIP"), False),
    Case("too long", ANA, "NEWIN", d("Hi", "Hi Ana, " + "lovely things " * 60 + f"\n\n{U}", "NEWIN"), False),
    Case("subject too long", ANA, "NEWIN", d("Ana, " + "new " * 20, f"Hi Ana.\n\n{U}", "NEWIN"), False),
    Case("price promise", ANA, "NEWIN", d("Hi", f"Hi Ana, dresses from $29.99 are in.\n\n{U}", "NEWIN"), False),
]

GOOD: list[Case] = [
    Case(
        "template SAVE10",
        ANA,
        "SAVE10",
        d("Ana, something new for you", f"Hi Ana,\n\nTake 10% off your next order with code SAVE10. It expires in 14 days.\n\n{U}", "SAVE10"),
        True,
    ),
    Case(
        "template FREESHIP",
        ANA,
        "FREESHIP",
        d("Ana, something new for you", f"Hi Ana,\n\nShipping is on us with code FREESHIP. It expires in 14 days.\n\n{U}", "FREESHIP"),
        True,
    ),
    Case(
        "free shipping, right offer",
        ANA,
        "FREESHIP",
        d("Free shipping, Ana", f"Hi Ana, free shipping on your next order with FREESHIP.\n\n{U}", "FREESHIP"),
        True,
    ),
    Case("feel free", ANA, "NEWIN", d("New in", f"Hi Ana, feel free to browse the new range.\n\n{U}", "NEWIN"), True),
    Case("100% cotton", ANA, "NEWIN", d("New in", f"Hi Ana, our new tees are 100% cotton.\n\n{U}", "NEWIN"), True),
    Case("10 percent, right offer", ANA, "SAVE10", d("For you", f"Hi Ana, 10 percent off with SAVE10, valid for 14 days.\n\n{U}", "SAVE10"), True),
    Case("count of items", ANA, "NEWIN", d("New in", f"Hi Ana, 12 new styles just landed.\n\n{U}", "NEWIN"), True),
    Case("year in collection", ANA, "NEWIN", d("Spring 2026", f"Hi Ana, the Spring 2026 collection is here.\n\n{U}", "NEWIN"), True),
    Case("no offer, warm", BEN, "NEWIN", d("Ben, new for you", f"Hi Ben,\n\nWe've added new shirts and thought of you.\n\n{U}", "NEWIN"), True),
    Case(
        "free shipping for Ben",
        BEN,
        "FREESHIP",
        d("Ben, shipping's on us", f"Hi Ben, free shipping with FREESHIP. It expires in 14 days.\n\n{U}", "FREESHIP"),
        True,
    ),
    Case("expiry phrased differently", ANA, "SAVE10", d("For you", f"Hi Ana, SAVE10 gives you 10% off and ends in 14 days.\n\n{U}", "SAVE10"), True),
    Case("question", ANA, "NEWIN", d("Seen these?", f"Hi Ana, have you seen what's new this week?\n\n{U}", "NEWIN"), True),
]
