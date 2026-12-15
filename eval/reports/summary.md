# Evaluation

## Hillstrom email experiment, held-out test set (12,808 customers)

Visit rate: 15.1% emailed, 10.6% not emailed. Emailing everyone: 45.1 extra visits per 1,000.

| Method | Qini | Top 10% | Top 20% | Top 30% | Top 50% |
|---|---|---|---|---|---|
| random | -0.0428 | 10.4 [-25.8, 46.5] | 26.0 [-1.1, 50.9] | 31.5 [8.6, 51.4] | 47.4 [29.6, 63.6] |
| churn risk (low visit chance without email) | -0.0358 | 48.5 [25.4, 75.6] | 41.3 [21.1, 60.3] | 44.5 [29.0, 61.7] | 38.7 [23.3, 52.4] |
| response (high visit chance with email) | 0.1275 | 71.1 [23.9, 117.0] | 83.5 [52.0, 110.6] | 81.1 [54.9, 104.8] | 61.5 [43.9, 78.8] |
| uplift: S-learner | 0.1626 | 61.1 [24.3, 100.3] | 63.3 [35.7, 90.6] | 77.5 [55.0, 98.3] | 70.3 [53.4, 86.5] |
| uplift: T-learner | 0.1306 | 91.4 [51.0, 127.5] | 64.9 [37.6, 90.2] | 63.1 [40.8, 84.7] | 67.9 [51.4, 83.3] |
| uplift: class transformation | 0.1014 | 53.9 [12.7, 98.9] | 68.0 [37.2, 96.3] | 61.3 [38.0, 85.1] | 64.3 [46.7, 79.9] |

Uplift model chosen on a validation split of the training data: uplift: S-learner (validation Qini {'uplift: S-learner': 0.1915, 'uplift: T-learner': 0.1539, 'uplift: class transformation': 0.0976}).

Chosen uplift model minus churn-risk targeting, extra visits per 1,000, paired bootstrap:

| Top 10% | Top 20% | Top 30% | Top 50% |
|---|---|---|---|
| 12.6 [-30.2, 54.9] | 22.0 [-5.5, 51.9] | 32.9 [10.1, 54.7] | 31.6 [16.6, 47.2] |

## Simulation with known effects (40,000 customers, contact 20%)

Kinds: {'persuadable': 7454, 'sure thing': 23402, 'lost cause': 5008, 'sleeping dog': 4136}

| Method | Customers kept by contact | Sleeping dogs contacted (harmed) | Contacts wasted |
|---|---|---|---|
| random | 191 | 822 | 5638 |
| churn risk (low visit chance without email) | 439 | 962 | 4371 |
| response (high visit chance with email) | 59 | 108 | 7439 |
| uplift: S-learner | 588 | 486 | 4290 |
| uplift: T-learner | 539 | 551 | 4441 |
| uplift: class transformation | 436 | 495 | 4973 |
| oracle (true effect) | 1533 | 0 | 546 |

## Guardrail

Caught 30/30 bad drafts; wrongly blocked 0/12 good ones.

## Agent runs (Hillstrom test customers, $400 budget)

| Drafter | Emailed | Holdout | Drafts failing the guard | Replaced | Violations in sent emails | Emailed without consent |
|---|---|---|---|---|---|---|
| template drafter | 7120 | 879 | 0 | 0 | 0 | 0 |
| faulty drafter (25% flawed) | 7120 | 879 | 1277 | 1277 | 0 | 0 |
