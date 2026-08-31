"""From a forecast to an order.

The forecast is not the deliverable -- the order is. This turns a demand
distribution over a lead time into three numbers a buyer can act on: when to
reorder, how much to hold against being wrong, and how many units to buy given
the case pack and minimum the supplier insists on.

Safety stock comes from the empirical spread of the forecaster's own lead-time
errors, not from a normal fitted to daily noise. On intermittent demand the
normal assumption understates the tail badly, and the tail is the entire point of
safety stock.
"""

import math
from dataclasses import dataclass

from .forecast import lead_time_distribution, quantile

# Standard normal inverse, used only as a fallback when there are too few
# backtest folds to take an empirical quantile.
_Z = {0.80: 0.8416, 0.85: 1.0364, 0.90: 1.2816, 0.925: 1.4395, 0.95: 1.6449,
      0.975: 1.9600, 0.98: 2.0537, 0.99: 2.3263, 0.995: 2.5758}


def z_for(service_level):
    best = min(_Z, key=lambda s: abs(s - service_level))
    return _Z[best]


SANITY_MULTIPLE = 3.0


@dataclass
class Plan:
    sku: str
    method: str
    review_days: int
    lead_time_days: int
    expected_lead_demand: float
    safety_stock: float
    reorder_point: float
    order_up_to: float
    order_quantity: int
    service_level: float
    basis: str
    capped: bool = False


def _round_to_pack(units, case_pack, min_order_qty):
    if units <= 0:
        return 0
    units = max(units, min_order_qty)
    if case_pack > 1:
        units = math.ceil(units / float(case_pack)) * case_pack
    return int(math.ceil(units))


def plan_sku(sku, units, method, on_hand=0.0, on_order=0.0, review_days=7,
             service_level=0.95, folds=20, min_train=90, promo_days=None):
    """Build the order decision for one SKU.

    Cover runs to the end of the next review cycle plus the lead time: order today
    and the next chance to correct it is a review period away, so the exposure
    window is both, not just the lead time.
    """
    window = sku.lead_time_days + review_days
    distribution = lead_time_distribution(units, window, method, folds=folds,
                                          min_train=min_train, promo_days=promo_days)
    expected = distribution["expected"]
    errors = distribution["errors"]

    if len(errors) >= 8:
        # How badly this method has under-forecast this SKU before, at the
        # service level asked for.
        safety = max(0.0, quantile(errors, service_level))
        basis = "empirical (%d folds)" % len(errors)
    else:
        safety = z_for(service_level) * distribution["sigma"]
        basis = "normal fallback (%d folds)" % len(errors)

    # A guard rail, the way a buyer would apply one: no plan may order more than a
    # few times what the SKU has actually been selling. One bulk order in the
    # history should not become a standing weekly commitment.
    trailing = units[-90:] or [0.0]
    ceiling = SANITY_MULTIPLE * (sum(trailing) / float(len(trailing))) * window
    proposed = expected + safety
    capped = proposed > ceiling
    # A ceiling of zero is not an exemption. A SKU that has sold nothing in three
    # months gets a plan of nothing, whatever the forecast says.
    reorder_point = min(proposed, ceiling) if capped else proposed
    position = on_hand + on_order
    raw_order = max(0.0, reorder_point - position)

    return Plan(
        sku=sku.sku, method=method, review_days=review_days,
        lead_time_days=sku.lead_time_days, expected_lead_demand=round(expected, 2),
        safety_stock=round(safety, 2), reorder_point=round(reorder_point, 2),
        order_up_to=round(reorder_point, 2),
        order_quantity=_round_to_pack(raw_order, sku.case_pack, sku.min_order_qty),
        service_level=service_level, basis=basis, capped=capped,
    )


def economic_order_quantity(annual_units, order_cost_cents, unit_cost_cents,
                            holding_rate=0.25):
    """Classic EOQ, kept for the cases where ordering genuinely costs something.

    It is deliberately not the default: EOQ assumes steady demand, and most of
    these SKUs do not have any.
    """
    holding_per_unit = max(1.0, unit_cost_cents * holding_rate)
    if annual_units <= 0:
        return 0
    return int(round(math.sqrt(2.0 * annual_units * order_cost_cents / holding_per_unit)))
