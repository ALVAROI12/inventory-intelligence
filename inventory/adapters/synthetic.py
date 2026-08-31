"""A generator with an answer key.

Real transaction logs show what was *sold*, which is not what was *demanded*: on a
day a SKU is out of stock, observed sales are censored and the forecaster is being
trained on the retailer's own failure. No public dataset labels those days.

So the generator keeps both series -- true demand and the censored sales a POS would
have recorded -- plus the promotion calendar, the price history and the demand
changepoints. That is what makes it possible to score whether an agent recovers
demand it never saw.
"""

import datetime as dt
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List

from ..schema import Dataset, DemandSeries, Sku

ARCHETYPES = (
    # name,          share, base/day, intermittency, seasonal amp, trend/yr
    ("steady",        0.30,  14.0,    0.02,          0.15,          0.00),
    ("seasonal",      0.18,   9.0,    0.05,          0.85,          0.02),
    ("intermittent",  0.24,   1.1,    0.62,          0.20,         -0.02),
    ("promo_driven",  0.12,   6.0,    0.10,          0.25,          0.00),
    ("declining",     0.09,  11.0,    0.05,          0.20,         -0.55),
    ("new_launch",    0.07,   0.0,    0.05,          0.25,          0.90),
)

DOW_SHAPE = (1.06, 1.02, 0.99, 1.04, 1.18, 0.92, 0.79)  # Mon..Sun


@dataclass
class GroundTruth:
    true_demand: Dict[str, List[float]] = field(default_factory=dict)
    promo_days: Dict[str, List[int]] = field(default_factory=dict)
    stockout_days: Dict[str, List[int]] = field(default_factory=dict)
    changepoints: Dict[str, List[int]] = field(default_factory=dict)
    archetype: Dict[str, str] = field(default_factory=dict)
    lost_units: Dict[str, float] = field(default_factory=dict)


def _weighted_choice(rng, pairs):
    r = rng.random()
    acc = 0.0
    for value, weight in pairs:
        acc += weight
        if r < acc:
            return value
    return pairs[-1][0]


def _poisson(rng, mean):
    """Knuth's method; fine at the rates retail demand actually runs at."""
    if mean <= 0:
        return 0
    if mean > 60:  # normal approximation keeps the loop bounded
        return max(0, int(round(rng.gauss(mean, math.sqrt(mean)))))
    limit, k, p = math.exp(-mean), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def generate(days=900, n_skus=180, seed=11, start=dt.date(2023, 1, 2),
             service_target=0.93):
    """Simulate demand, then simulate a retailer serving it imperfectly."""
    rng = random.Random(seed)
    archetype_choices = [(row[0], row[1]) for row in ARCHETYPES]
    spec = dict((row[0], row) for row in ARCHETYPES)

    skus, series, truth = {}, {}, GroundTruth()

    for index in range(n_skus):
        code = "SKU-%04d" % (1000 + index)
        name = _weighted_choice(rng, archetype_choices)
        _, _, base, intermittency, amplitude, trend = spec[name]

        price = rng.choice([295, 495, 795, 1295, 1995, 3495, 5995])
        cost = int(round(price * rng.uniform(0.45, 0.7)))
        lead_time = rng.choice([3, 5, 7, 7, 10, 14, 21])
        launch_day = rng.randrange(0, days // 2) if name == "new_launch" else 0
        peak_day = rng.randrange(0, 365)
        level = base * rng.lognormvariate(0, 0.5)

        promo_days, changepoints = [], []
        day = rng.randrange(0, 60)
        while day < days:
            if name == "promo_driven" or rng.random() < 0.45:
                length = rng.choice([3, 5, 7, 14])
                promo_days.extend(range(day, min(days, day + length)))
                day += length
            day += rng.randrange(25, 95)
        promo_set = set(promo_days)

        # One or two genuine level shifts: a listing win, a competitor, a recipe change.
        for _ in range(rng.choice([0, 0, 1, 1, 2])):
            changepoints.append(rng.randrange(90, days - 60))
        changepoints.sort()

        true_demand = []
        for t in range(days):
            if t < launch_day:
                true_demand.append(0.0)
                continue
            date = start + dt.timedelta(days=t)
            seasonal = 1.0 + amplitude * math.cos(2 * math.pi * ((t + peak_day) % 365) / 365.0)
            growth = math.exp(trend * (t - launch_day) / 365.0)
            mean = level * seasonal * growth * DOW_SHAPE[date.weekday()]
            if t in promo_set:
                mean *= rng.uniform(2.0, 4.5)
            if rng.random() < intermittency:
                mean = 0.0
            true_demand.append(float(_poisson(rng, mean)))

        # Level shifts are persistent, not one-day spikes: everything after the
        # changepoint moves to the new level and stays there.
        for point in changepoints:
            factor = rng.uniform(0.45, 1.9)
            for t in range(point, days):
                true_demand[t] *= factor

        sold, on_hand, stockouts, lost = [], 0.0, [], 0.0
        # A simple periodic-review retailer: good enough to produce realistic gaps.
        review_every = rng.choice([7, 7, 14])
        pipeline = {}
        target_cover = lead_time + review_every
        for t in range(days):
            on_hand += pipeline.pop(t, 0.0)
            demand = true_demand[t]
            served = min(demand, on_hand)
            if served < demand:
                stockouts.append(t)
                lost += demand - served
            on_hand -= served
            sold.append(served)
            if t % review_every == 0:
                recent = true_demand[max(0, t - 28):t] or [level]
                daily = sum(recent) / max(1, len(recent))
                target = daily * target_cover * (1.0 + (1.0 - service_target) * 3)
                order = max(0.0, target - on_hand - sum(pipeline.values()))
                if order > 0:
                    pipeline[t + lead_time] = pipeline.get(t + lead_time, 0.0) + order

        demand_series = DemandSeries(code, start, sold,
                                     [int(round(u * price)) for u in sold])
        series[code] = demand_series
        skus[code] = Sku(sku=code, description="%s item %d" % (name.replace("_", " "), index),
                         unit_cost=cost, unit_price=price, lead_time_days=lead_time,
                         case_pack=rng.choice([1, 1, 6, 12]),
                         min_order_qty=rng.choice([0, 0, 12, 24]))
        truth.true_demand[code] = true_demand
        truth.promo_days[code] = promo_days
        truth.stockout_days[code] = stockouts
        truth.changepoints[code] = changepoints
        truth.archetype[code] = name
        truth.lost_units[code] = round(lost, 2)

    dataset = Dataset(name="synthetic", skus=skus, series=series, start=start,
                      end=start + dt.timedelta(days=days - 1),
                      notes={"seed": seed, "service_target": service_target},
                      promotions=dict(truth.promo_days))
    return dataset, truth
