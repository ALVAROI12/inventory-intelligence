"""One normalized shape, whatever the source.

A forecaster should not know whether its history came from a Walmart competition
file, a UK gift wholesaler's spreadsheet, or a generator. Every adapter produces
these three things and nothing else.
"""

import datetime as dt
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Sku:
    sku: str
    description: str
    unit_cost: int = 0            # cents
    unit_price: int = 0           # cents, most recent observed
    lead_time_days: int = 7
    case_pack: int = 1            # order in multiples of this
    min_order_qty: int = 0
    shelf_life_days: Optional[int] = None

    @property
    def margin(self):
        if not self.unit_price:
            return 0.0
        return (self.unit_price - self.unit_cost) / float(self.unit_price)


@dataclass
class DemandSeries:
    """Daily units for one SKU over a contiguous date range, zeros included.

    Zeros are the point. Retail demand is intermittent -- a SKU that sold on 40 of
    900 days is normal, and a series that silently skips its zero days will make
    every forecaster look good and every safety stock too small.
    """
    sku: str
    start: dt.date
    units: List[float] = field(default_factory=list)
    revenue: List[int] = field(default_factory=list)

    def __len__(self):
        return len(self.units)

    @property
    def end(self):
        return self.start + dt.timedelta(days=len(self.units) - 1)

    def dates(self):
        return [self.start + dt.timedelta(days=i) for i in range(len(self.units))]

    def index_of(self, date):
        return (date - self.start).days

    def slice(self, start_index, end_index):
        out = DemandSeries(self.sku, self.start + dt.timedelta(days=start_index))
        out.units = self.units[start_index:end_index]
        out.revenue = self.revenue[start_index:end_index]
        return out

    def total(self):
        return sum(self.units)

    def nonzero_days(self):
        return sum(1 for u in self.units if u > 0)


@dataclass
class Dataset:
    name: str
    skus: Dict[str, Sku]
    series: Dict[str, DemandSeries]
    start: dt.date
    end: dt.date
    notes: Dict[str, object] = field(default_factory=dict)
    # Day indices on promotion, per SKU. This is a plan the retailer owns, past and
    # future alike -- not something to be inferred and not part of the answer key.
    promotions: Dict[str, List[int]] = field(default_factory=dict)

    def horizon_days(self):
        return (self.end - self.start).days + 1

    def summary(self):
        counts = [s.nonzero_days() for s in self.series.values()]
        return {
            "name": self.name,
            "skus": len(self.series),
            "days": self.horizon_days(),
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "total_units": round(sum(s.total() for s in self.series.values()), 2),
            "median_selling_days": sorted(counts)[len(counts) // 2] if counts else 0,
        }
