"""Run a policy forward against demand it has not seen.

A forecast error measure does not tell a buyer anything they can act on. Two
policies with identical WAPE can differ by a month of working capital. So the
policies here are judged the way the business judges them: how much demand they
served, and how much stock they had to hold to serve it.

The setup is deliberately honest in one respect that matters. Every policy sees
only the sales history a POS would have recorded -- censored on the days stock ran
out -- and every policy is scored against true demand, including the demand it
never got to observe.
"""

import statistics
from dataclasses import dataclass, field
from typing import Dict, List

from . import censoring
from . import forecast as F
from .policy import _round_to_pack, plan_sku


@dataclass
class Result:
    sku: str
    policy: str
    demanded: float = 0.0
    served: float = 0.0
    lost: float = 0.0
    stockout_days: int = 0
    days: int = 0
    on_hand_days: float = 0.0          # unit-days of stock held
    orders: int = 0
    ordered_units: float = 0.0
    unit_cost: int = 0
    unit_price: int = 0

    @property
    def fill_rate(self):
        return self.served / self.demanded if self.demanded else 1.0

    @property
    def day_service(self):
        return 1.0 - (self.stockout_days / float(self.days)) if self.days else 1.0

    @property
    def average_on_hand(self):
        return self.on_hand_days / float(self.days) if self.days else 0.0

    @property
    def holding_value_cents(self):
        return self.average_on_hand * self.unit_cost

    @property
    def lost_revenue_cents(self):
        return self.lost * self.unit_price

    @property
    def turns(self):
        """Annualised inventory turns -- how many times the shelf emptied."""
        if self.average_on_hand <= 0:
            return 0.0
        return (self.served / self.days) * 365.0 / self.average_on_hand


# -- policies -----------------------------------------------------------------
# Each takes the observed history so far and the current position, and returns
# units to order today.

def weeks_of_cover(weeks):
    """The rule of thumb most small operators actually run: hold N weeks of
    whatever last month looked like."""
    def policy(sku, observed, position, review_days, state):
        window = observed[-28:] or [0.0]
        daily = sum(window) / float(len(window))
        target = daily * weeks * 7
        return max(0.0, target - position)
    policy.__name__ = "cover_%dw" % weeks
    return policy


def naive_reorder(sku, observed, position, review_days, state):
    """Trailing average across the exposure window, no allowance for being wrong."""
    window = observed[-28:] or [0.0]
    daily = sum(window) / float(len(window))
    target = daily * (sku.lead_time_days + review_days)
    return max(0.0, target - position)


def agent_policy(service_level=0.95, reselect_every=90, folds=20, min_train=90,
                 repair_censoring=True, use_promotions=True):
    """Per-SKU method selection on a history repaired for stockouts, then a reorder
    point built from that method's own lead-time error distribution."""
    def policy(sku, observed, position, review_days, state):
        window = sku.lead_time_days + review_days
        if repair_censoring:
            observed, _ = censoring.repair(observed)
        if state.get("method") is None or state["age"] >= reselect_every:
            chosen = F.select_method(observed, window, folds=6, min_train=min_train)
            state["method"] = chosen["method"] if chosen else "moving_average"
            state["age"] = 0
        plan = plan_sku(sku, observed, state["method"], on_hand=position, on_order=0.0,
                        review_days=review_days, service_level=service_level,
                        folds=folds, min_train=min_train,
                        promo_days=state.get("promo_days") if use_promotions else None)
        # Raw units: the simulator applies pack and minimum rounding to every
        # policy alike, so no policy is charged for a constraint the others dodge.
        return max(0.0, plan.reorder_point - position)
    suffix = ("" if repair_censoring else "_raw") + ("" if use_promotions else "_blind")
    policy.__name__ = "agent_%d%s" % (int(service_level * 100), suffix)
    return policy


POLICIES = {
    "cover_2w": weeks_of_cover(2),
    "cover_3w": weeks_of_cover(3),
    "cover_4w": weeks_of_cover(4),
    "cover_6w": weeks_of_cover(6),
    "cover_8w": weeks_of_cover(8),
    "naive_reorder": naive_reorder,
    "agent_90": agent_policy(0.90),
    "agent_95": agent_policy(0.95),
    "agent_98": agent_policy(0.98),
    "agent_99": agent_policy(0.99),
    # Ablation: the same agent trained on the censored history it was given.
    "agent_95_raw": agent_policy(0.95, repair_censoring=False),
    "agent_98_raw": agent_policy(0.98, repair_censoring=False),
    "agent_95_blind": agent_policy(0.95, use_promotions=False),
    "agent_98_blind": agent_policy(0.98, use_promotions=False),
}


# -- the simulation -----------------------------------------------------------

def simulate_sku(sku, true_demand, observed, policy, policy_name, start_index,
                 review_days=7, promo_days=()):
    """Walk the period forward one day at a time.

    Ordering happens on review days; stock arrives after the lead time; demand
    that arrives with an empty shelf is lost, not backordered -- which is how
    retail actually behaves.
    """
    result = Result(sku=sku.sku, policy=policy_name, unit_cost=sku.unit_cost,
                    unit_price=sku.unit_price)
    on_hand, pipeline = 0.0, {}
    state = {"method": None, "age": 0, "promo_days": set(promo_days)}

    for t in range(start_index, len(true_demand)):
        on_hand += pipeline.pop(t, 0.0)

        if (t - start_index) % review_days == 0:
            position = on_hand + sum(pipeline.values())
            order = _round_to_pack(policy(sku, observed[:t], position, review_days, state),
                                   sku.case_pack, sku.min_order_qty)
            state["age"] = state.get("age", 0) + review_days
            if order > 0:
                arrival = t + sku.lead_time_days
                pipeline[arrival] = pipeline.get(arrival, 0.0) + order
                result.orders += 1
                result.ordered_units += order

        demand = true_demand[t]
        served = min(demand, on_hand)
        on_hand -= served

        result.demanded += demand
        result.served += served
        result.lost += demand - served
        if demand > served:
            result.stockout_days += 1
        result.on_hand_days += on_hand
        result.days += 1

    return result


def simulate(dataset, truth, policy_name, start_fraction=0.6, review_days=7,
             skus=None):
    """Run one policy across the catalogue over the holdout period."""
    policy = POLICIES[policy_name]
    codes = skus or list(dataset.series)
    results = []
    for code in codes:
        series = dataset.series[code]
        start_index = int(len(series) * start_fraction)
        demand = truth.true_demand[code] if truth else series.units
        results.append(simulate_sku(dataset.skus[code], demand, series.units, policy,
                                    policy_name, start_index, review_days,
                                    dataset.promotions.get(code, ())))
    return results


def aggregate(results):
    """Catalogue-level numbers. Fill rate is unit-weighted, because a 100% service
    level on a SKU that sells twice a year should not offset a stockout on the
    best seller."""
    demanded = sum(r.demanded for r in results)
    served = sum(r.served for r in results)
    lost = sum(r.lost for r in results)
    return {
        "skus": len(results),
        "fill_rate": served / demanded if demanded else 1.0,
        "day_service": statistics.mean([r.day_service for r in results]) if results else 1.0,
        "lost_units": round(lost, 1),
        "lost_revenue": sum(r.lost_revenue_cents for r in results) / 100.0,
        "avg_inventory_units": round(sum(r.average_on_hand for r in results), 1),
        "avg_inventory_value": round(sum(r.holding_value_cents for r in results) / 100.0, 2),
        "orders": sum(r.orders for r in results),
        "turns": statistics.median([r.turns for r in results if r.turns > 0] or [0.0]),
    }
