"""What a buyer should look at before approving the buy.

A plan for 2,500 SKUs is not something anyone reads. These are the lines where
the plan is either about to cost money or cannot be trusted, ranked by what is at
stake.
"""

import statistics
from dataclasses import dataclass, field
from typing import List

from . import censoring
from .forecast import WEEK, promo_lift


@dataclass
class Finding:
    kind: str
    severity: str
    sku: str
    summary: str
    value: float = 0.0            # dollars at stake, for ranking
    detail: List[str] = field(default_factory=list)


def _money(cents):
    whole, frac = divmod(abs(int(cents)), 100)
    return "%s$%s.%02d" % ("-" if cents < 0 else "", "{:,}".format(whole), frac)


def find_censored_history(dataset, min_days=10):
    """The SKUs whose own sales history is the least trustworthy input."""
    out = []
    for code, series in dataset.series.items():
        flagged = censoring.detect(series.units)
        if len(flagged) < min_days:
            continue
        sku = dataset.skus[code]
        rate = statistics.mean([u for u in series.units if u > 0] or [0.0])
        lost = rate * len(flagged)
        out.append(Finding(
            kind="censored_history", severity="HIGH", sku=code,
            summary="%d day(s) look like an empty shelf, not quiet demand -- roughly "
                    "%.0f units of demand never reached the till"
                    % (len(flagged), lost),
            value=lost * sku.unit_price / 100.0,
            detail=["forecasts trained on this series will run low until it is repaired"]))
    return out


def find_dead_stock(dataset, quiet_days=120):
    """Nothing sold in months. Every unit of it is working capital on a shelf."""
    out = []
    for code, series in dataset.series.items():
        tail = series.units[-quiet_days:]
        if len(tail) < quiet_days or any(u > 0 for u in tail):
            continue
        sku = dataset.skus[code]
        out.append(Finding(
            kind="dead_stock", severity="MEDIUM", sku=code,
            summary="no sales in %d days (last sold %s)"
                    % (quiet_days, _last_sold(series)),
            value=series.total() * sku.unit_cost / 100.0 / 12.0,
            detail=["stop reordering; clear or write down"]))
    return out


def _last_sold(series):
    for offset in range(len(series.units) - 1, -1, -1):
        if series.units[offset] > 0:
            return (series.start + __import__("datetime").timedelta(days=offset)).isoformat()
    return "never"


def find_demand_breaks(dataset, window=56, ratio=1.6, min_units=30):
    """A level shift, not a bad week.

    Compares the last two months against the two before them. A SKU that has
    genuinely halved needs its buy cut now, not after the forecast catches up.
    """
    out = []
    for code, series in dataset.series.items():
        units = series.units
        if len(units) < 2 * window:
            continue
        recent = sum(units[-window:])
        prior = sum(units[-2 * window:-window])
        if recent + prior < min_units:
            continue
        if prior > 0 and recent / prior >= ratio:
            direction, severity = "up", "MEDIUM"
        elif recent > 0 and prior / max(recent, 1e-9) >= ratio:
            direction, severity = "down", "HIGH"
        elif prior > 0 and recent == 0:
            direction, severity = "down", "HIGH"
        else:
            continue
        sku = dataset.skus[code]
        change = recent - prior
        out.append(Finding(
            kind="demand_break_%s" % direction, severity=severity, sku=code,
            summary="demand stepped %s: %.0f units in the last %d days against %.0f "
                    "in the %d before" % (direction, recent, window, prior, window),
            value=abs(change) * sku.unit_price / 100.0,
            detail=["the forecast will take weeks to follow this on its own"]))
    return out


def find_promotions_that_do_nothing(dataset, min_promo_days=10):
    """Discounts that moved no extra units are margin given away for free."""
    out = []
    for code, promo_days in dataset.promotions.items():
        if code not in dataset.series or len(promo_days) < min_promo_days:
            continue
        series = dataset.series[code]
        lift = promo_lift(series.units, promo_days)
        if lift > 1.15:
            continue
        sku = dataset.skus[code]
        promoted_units = sum(series.units[i] for i in promo_days if i < len(series.units))
        out.append(Finding(
            kind="promotion_without_lift", severity="MEDIUM", sku=code,
            summary="%d promotion days moved %.2fx normal volume -- effectively no lift"
                    % (len(promo_days), lift),
            value=promoted_units * (sku.unit_price - sku.unit_cost) * 0.2 / 100.0,
            detail=["discount is being given to demand that was going to arrive anyway"]))
    return out


def find_margin_problems(dataset, floor=0.05):
    out = []
    for code, sku in dataset.skus.items():
        if not sku.unit_price or code not in dataset.series:
            continue
        if sku.margin >= floor:
            continue
        series = dataset.series[code]
        out.append(Finding(
            kind="margin_leak", severity="HIGH", sku=code,
            summary="sells at %s against a cost of %s -- %.1f%% margin"
                    % (_money(sku.unit_price), _money(sku.unit_cost), 100 * sku.margin),
            value=series.total() * max(0, sku.unit_cost - sku.unit_price) / 100.0))
    return out


def collect(dataset):
    findings = []
    findings += find_censored_history(dataset)
    findings += find_demand_breaks(dataset)
    findings += find_dead_stock(dataset)
    findings += find_promotions_that_do_nothing(dataset)
    findings += find_margin_problems(dataset)
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    findings.sort(key=lambda f: (order[f.severity], -f.value))
    return findings
