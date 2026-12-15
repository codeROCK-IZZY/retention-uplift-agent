# Retention campaigns targeted by uplift, not churn risk

[![CI](https://github.com/codeROCK-IZZY/retention-uplift-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/codeROCK-IZZY/retention-uplift-agent/actions/workflows/ci.yml)

Most retention campaigns email the customers a churn model says are most likely to leave. That answers the wrong question. A customer who is about to leave whatever you send is a wasted email. Some customers leave *because* you emailed them: the "we miss you" message reminds them they are paying for something they don't use. The question a campaign budget should answer is: **whose behaviour will this email change?** That quantity is uplift.

This project is a LangGraph agent that plans a re-engagement campaign that way:

```
score (uplift model) -> select (budget, consent, 10% holdout) -> draft (template or Claude)
      -> guard (offer, amounts, deadlines, PII, unsubscribe) -> review (human approval interrupt) -> export
```

It is evaluated on the **Hillstrom email experiment**, a real randomized test of 64,000 customers released by Kevin Hillstrom (MineThatData, 2008). Because emails were assigned at random, the effect of any targeting policy can be measured on held-out customers without trusting a model. The train/test split was committed before any model was trained ([first commit](data/split.json)).

## Results

**On the real experiment.** Test set: 12,808 customers. The women's email raised the visit rate from 10.6% to 15.1%.

![Qini curves](eval/reports/qini.svg)

| Targeting | Qini | Extra visits per 1,000 emails, top 20% | Top 30% | Top 50% |
|---|---|---|---|---|
| Random | -0.04 | 26 [-1, 51] | 32 [9, 51] | 47 [30, 64] |
| **Churn risk** (least likely to visit without an email) | -0.04 | 41 [21, 60] | 45 [29, 62] | 39 [23, 52] |
| Response model (most likely to visit after an email) | 0.13 | 84 [52, 111] | 81 [55, 105] | 62 [44, 79] |
| **Uplift, S-learner** (chosen on validation data) | **0.16** | 63 [36, 91] | 78 [55, 98] | **70 [53, 87]** |
| Uplift, T-learner | 0.13 | 65 [38, 90] | 63 [41, 85] | 68 [51, 83] |
| Uplift, class transformation | 0.10 | 68 [37, 96] | 61 [38, 85] | 64 [47, 80] |

95% bootstrap intervals in brackets. Uplift targeting beats churn-risk targeting by **33 extra visits per 1,000 at the top 30% [10, 55]** and **32 at the top 50% [17, 47]**, paired bootstrap. At the top 50%, churn-risk targeting does worse than picking customers at random.

To be plain about what the data doesn't show: on this dataset, a simple response model is as good as the uplift models at small budgets. Its intervals overlap theirs everywhere, and it leads at the top 20%. Hillstrom's customers who respond to the email are mostly the ones it persuades. That doesn't hold in general, and the simulation shows when it fails.

**In a simulation where the truth is known.** A subscription business with four hidden kinds of customer: persuadable, sure thing, lost cause, and sleeping dog (contact makes them more likely to leave). Policies were trained on a randomized pilot and judged on 40,000 new customers, contacting 20%:

| Targeting | Customers kept by contacting them | Sleeping dogs contacted | Contacts wasted on sure things and lost causes |
|---|---|---|---|
| Random | 191 | 822 | 5,638 |
| Churn risk | 439 | **962** | 4,371 |
| Response model | 59 | 108 | 7,439 |
| **Uplift, S-learner** | **588** | 486 | 4,290 |
| Perfect knowledge (upper bound) | 1,533 | 0 | 546 |

Churn-risk targeting contacts the most sleeping dogs, because they look at-risk. Here the response model collapses: it picks sure things, who "respond" by staying anyway. The uplift model keeps a third more customers than churn targeting, harms half as many, and still captures only 38% of what perfect knowledge would. Uplift models are noisy, and that gap is the honest headroom.

**The agent, end to end.** On the Hillstrom test customers, with a $400 budget, $7.23 of revenue per visit (measured on the training data) and a 15% offer redemption rate (an assumption):

| Drafter | Emailed | Held out to measure the campaign | Drafts failing the guardrail | Bad emails sent | Emailed without consent |
|---|---|---|---|---|---|
| Template | 7,120 | 879 | 0 | **0** | **0** |
| Faulty (25% of drafts get a flaw, standing in for an LLM) | 7,120 | 879 | 1,277 | **0** | **0** |

Every failing draft was replaced by the template for the same offer. At $7.23 a visit, no discount pays for itself, so the agent sent plain "new arrivals" emails to everyone it chose. With these numbers, that's the right answer. The offer logic switches to discounts when the value per visit is higher.

**The guardrail** stops 30 of 30 hand-written bad drafts and passes 12 of 12 good ones. The bad drafts cover:

- a bigger discount than the offer gives;
- dollar amounts;
- "free" anything other than shipping;
- invented deadlines and false urgency;
- email addresses, phone numbers, location or spend history;
- leaked instructions;
- an offer code the customer isn't eligible for;
- no unsubscribe line.

I wrote both the drafts and the guardrail, so this shows the guardrail does what it claims. It doesn't show that it catches every bad message an LLM could write.

## Found along the way

- **Model selection leaked.** The first version picked the "best" uplift model by its score on the test set. The choice is now made on a validation split of the training data. It picked the same model, but the first numbers had no right to be trusted.
- **Customers were silently dropped.** If the uplift suggested a paid offer that didn't pay for itself, the customer was skipped, instead of getting the free email. Fixing it raised the customers worth emailing from 3,187 to 9,503 and made the budget the binding constraint.
- **The guardrail blocked "100% cotton"** as an unauthorised discount. Percentages followed by a material are now product descriptions.

## Using it

```
pip install -e ".[dev]"
retention eval --gate      # downloads the dataset (checked by SHA-256), writes eval/reports/
pytest
```

```python
from retention.graph import build_graph
from retention.models import SLearner
from retention.offers import ClaudeDrafter          # or leave drafter out for templates
from langgraph.types import Command

graph = build_graph(SLearner().fit(X, t, y), drafter=ClaudeDrafter())
state = graph.invoke({"customers": [...], "consent": [...], "features": X_new, "budget": 400,
                      "value_per_visit": 7.23, "require_review": True}, {"configurable": {"thread_id": "q1"}})
state["__interrupt__"][0].value      # summary and a sample email for the approver
graph.invoke(Command(resume={"approve": True}), {"configurable": {"thread_id": "q1"}})
```

The Claude drafter uses LangChain's structured output (`claude-opus-5-5`). The CRM note is passed as data, and the guardrail checks the result like any other draft. The evaluation doesn't call it (each run would cost money). The faulty drafter is how the evaluation tests that a misbehaving LLM can't get a bad email out.

## Limitations

- Hillstrom measures website visits over two weeks after one email, not churn. It's the best public randomized experiment of this kind; real churn needs a longer outcome window.
- The value of a visit comes from the data; the redemption rate and the offer thresholds are assumptions. A real deployment should A/B test the offers.
- The simulation's four kinds of customer are a modelling choice, and its numbers show the direction of the effects, not their size in your business.
- The holdout group makes the campaign measurable, but measuring it afterwards (and retraining) is not automated here.

## License

MIT. The Hillstrom dataset is not redistributed; it is downloaded from MineThatData on first use.
