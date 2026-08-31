# Inventory intelligence for multi-location retail

Forecast demand per SKU, turn that into a buy, and flag the lines a buyer should
not trust. Runs on real public data and on a generator that keeps an answer key.

```
python3 -m inventory --source synthetic --out out            # 180 SKUs, 900 days
python3 -m inventory --source online_retail_ii --out out     # 2,543 real SKUs
python3 evaluate.py --seeds 11 23 47                         # agent vs the rules
python3 -m unittest discover -s tests -v                     # 20 tests
```

Standard library only, except `openpyxl` to read the one real dataset's `.xlsx`.

## The result

A policy is only better if it serves more demand from **less** stock. Matching one
number while ignoring the other is how inventory projects get sold and then quietly
abandoned, so both are always reported together.

Scored against true demand — including the demand no policy was allowed to
observe — over the holdout of three independently generated periods:

| policy | fill rate | inventory at cost | lost sales |
|---|---:|---:|---:|
| `cover_2w` | 0.759 | $50,726 | $2,136,987 |
| `cover_3w` | 0.870 | $110,503 | $1,149,101 |
| `cover_4w` | 0.923 | $183,295 | $676,012 |
| `cover_6w` | 0.961 | $348,596 | $338,150 |
| `naive_reorder` | 0.816 | $57,279 | $1,534,377 |
| **`agent_95`** | **0.928** | **$91,439** | **$606,297** |
| `agent_99` | 0.936 | $100,826 | $543,417 |

The agent serves more demand than a four-week cover rule while holding **50% less
inventory** — and reaches 0.936 for less than a third of what the six-week rule
ties up to reach 0.961.

On forecast accuracy alone, as lead-time cover error (lower is better):

| | cover error |
|---|---:|
| `naive` (last value) | 0.705 |
| `seasonal_naive` | 0.373 |
| `moving_average` | 0.272 |
| **agent (per-SKU selection)** | **0.224** |

Both ablations earn their place:

| variant | fill rate | inventory | what it loses |
|---|---:|---:|---|
| `agent_95` | 0.928 | $91,439 | — |
| `agent_95_raw` | 0.920 | $95,572 | no repair of stockout-censored history |
| `agent_95_blind` | 0.899 | $135,285 | no promotion calendar |

## What actually made the difference

The first working version lost to a four-weeks-of-cover rule of thumb. Three
diagnoses, in the order they were found, are the whole project.

**A forecast scored on daily error recommends never ordering anything.** On a SKU
that sells on 20% of days, the forecast minimising daily MAE is all zeros — the
median day really is zero, so the error measure rewards ordering nothing. Ranked
that way, last-value beat Croston on exactly the SKUs Croston exists for. Model
selection is scored on **lead-time cover error** instead: how far total demand over
the next lead time was from what the method said. That is the number the reorder
point consumes. Daily MASE and WAPE are still reported — they are what a forecasting
audience expects — they are just not what picks the model. With the change,
selection started choosing what domain knowledge predicts:

| archetype | most-picked method | share |
|---|---|---:|
| intermittent | `croston_sba` | 15 of 27 |
| steady | `moving_average` | 22 of 29 |
| seasonal | `seasonal_naive` | 6 of 16 |
| declining | `moving_average` | 8 of 14 |

(One period. Across all three the agent picks `moving_average` 116 times,
`croston_sba` 107, `seasonal_naive` 53, `seasonal_ses` 38, `ses` 26, `theta` 20.)

A tendency, not a rule — selection is per SKU and answers to the backtest, not to
the label. But the tendency is the right one, and it was not there before.

**A rule of thumb beat the model because the model was blind to the promo
calendar.** A promotion multiplies demand two to four times for a week. No
forecaster sees that coming, so the cover rule — holding four weeks of everything —
absorbed promotions by brute force while the agent, covering seventeen days, ran out
every time. A promotion calendar is not something to infer: it is a plan the
retailer owns, past and future. Given it, the agent estimates each SKU's own lift
from its history, fits the baseline on deflated non-promotion days, and re-applies
the lift only on the days the calendar names. That single change moved fill from
0.899 to 0.928 **and** cut inventory by a third.

**Repairing stockouts nearly ordered $343,000 of a discontinued product.** A POS
records sales, not demand: on a day stock runs out the two differ, and a forecaster
trained on that history learns the retailer's own stockouts as customer behaviour.
The detector finds improbable zero-runs from the shape of the series alone — for a
SKU selling on 70% of days, four consecutive zeros is about one in a hundred and
twenty — and refills them. On the real data it immediately went wrong: a SKU with no
sales in its final 236 days was read as one enormous stockout and refilled at the
rate of two 1,300-unit pallet orders sitting next to the gap. Three fixes, all of
which are now tests: cap the repairable run at a month (longer is a delisting, not
a delivery), take the **median** of neighbouring days rather than the mean, and give
every plan a sanity band no forecast may exceed. The real buy dropped from $1.30M
to $953k.

## How it works

| Stage | What it does |
|---|---|
| Adapter | Any source into one schema: daily units per SKU, zeros included. |
| Censoring repair | Finds improbable zero-runs and refills them, conservatively. |
| Selection | Per SKU, backtests seven methods on rolling origins, picks on cover error. |
| Promotion lift | Each SKU's own lift, applied only on calendar days. |
| Policy | Reorder point from the empirical spread of that method's lead-time errors. |
| Sanity band | No plan exceeds three times what the SKU has actually been selling. |
| Exceptions | Censored history, demand breaks, dead stock, promotions with no lift. |

Safety stock comes from the **empirical** distribution of the chosen method's own
lead-time errors, not a normal fitted to daily noise, which understates the tail on
every intermittent SKU. Backtest origins step weekly rather than by a whole horizon:
a safety stock set from the 95th percentile of six numbers is really just the worst
of six, which is why an earlier version stopped responding when asked for a higher
service level.

## Data

**`online_retail_ii`** — real and public. Two years of a UK gift wholesaler,
1,067,371 lines, Dec 2009 to Dec 2011, from the
[UCI archive](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (no account
needed). Useful precisely because it has not been cleaned. Every rule applied is
counted and reported rather than assumed:

| rule | rows |
|---|---:|
| read | 1,067,371 |
| kept | 1,055,153 |
| not a product (postage, bank charges, manual adjustments) | 6,093 |
| returns and cancellations netted against demand | 18,285 |
| zero-price lines | 6,116 |
| absurd quantities | 9 |

The file has no cost, lead time or promotion columns. Cost is assumed at a 42%
margin and lead time at 14 days — stated as assumptions in `notes`, and never
presented as data. There is no promotion calendar, so the promo stage is inert on
this source; the generator is where that gets measured.

**`synthetic`** — the answer key. Six demand archetypes, weekly and annual
seasonality, promotions, level shifts, and a simulated retailer that runs out of
stock, so the generator keeps both **true demand** and the **censored sales a POS
would have recorded**. No public dataset labels its stockout days, and without those
labels there is no way to score whether an agent recovers demand it never saw.

Stockout detection, scored against those labels across the three periods:
**precision 0.751, recall 0.518** on the 12,883 days the sales history hid — from
series shape alone, with no inventory column to consult.
Deliberately conservative — a false flag invents demand and inflates stock, so the
threshold misses some real stockouts rather than imagining any.

**Kaggle sources** (M5 / Walmart, Corporación Favorita, Instacart) need a Kaggle
account, so they are not wired in here. The adapter layer is where they would go:
anything that produces daily units per SKU works with the rest unchanged.

## Tests

20 tests. Beyond the invariants, the two worst bugs in this project were silent, and
both are now gates: a forecaster that looked excellent while recommending nothing
ever be ordered, and a stockout repair that invented a year of demand for a
discontinued product. Three outcome tests assert the agent serves more demand than
the cover rule, holds less stock doing it, and loses ground when the promotion
calendar is taken away.
