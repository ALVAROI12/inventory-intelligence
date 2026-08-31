"""Invariants and behavioural gates for the inventory agent.

The behavioural ones exist because two of the worst bugs in this project were
silent: a forecaster that looked excellent by minimising daily error while
recommending that nothing ever be ordered, and a stockout repair that invented a
year of demand for a discontinued product. Both are now tests.
"""

import datetime as dt
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inventory import censoring
from inventory import forecast as F
from inventory.adapters.synthetic import generate
from inventory.policy import plan_sku
from inventory.schema import Sku
from inventory.simulate import aggregate, simulate


def sku(**kwargs):
    base = dict(sku="S1", description="test", unit_cost=500, unit_price=1000,
                lead_time_days=7, case_pack=1, min_order_qty=0)
    base.update(kwargs)
    return Sku(**base)


class SchemaTests(unittest.TestCase):
    def test_series_keeps_its_zero_days(self):
        dataset, _ = generate(days=200, n_skus=8, seed=3)
        for series in dataset.series.values():
            self.assertEqual(len(series), 200)
            self.assertEqual(series.end, dataset.end)

    def test_the_generator_is_deterministic(self):
        first, _ = generate(days=200, n_skus=8, seed=3)
        second, _ = generate(days=200, n_skus=8, seed=3)
        for code in first.series:
            self.assertEqual(first.series[code].units, second.series[code].units)


class ForecastTests(unittest.TestCase):
    def test_croston_beats_averaging_on_intermittent_demand(self):
        units = [0.0] * 300
        for i in range(10, 300, 11):
            units[i] = 12.0
        rate = sum(units) / len(units)
        croston = F.croston_sba(units, 14)[0]
        self.assertLess(abs(croston - rate), rate * 0.5,
                        "Croston should recover the underlying rate")

    def test_selection_never_recommends_forecasting_nothing(self):
        """The trap: on a series that is mostly zeros, the daily-MAE-optimal
        forecast is all zeros, and a buyer following it never orders again."""
        dataset, truth = generate(days=600, n_skus=40, seed=5)
        intermittent = [c for c in dataset.series
                        if truth.archetype[c] == "intermittent"][:8]
        self.assertTrue(intermittent)
        for code in intermittent:
            units = dataset.series[code].units
            best = F.select_method(units, 21)
            predicted = sum(F.forecast(units, 21, best["method"]))
            self.assertGreater(predicted, 0.0,
                               "%s: selected %s forecasts nothing"
                               % (code, best["method"]))

    def test_last_value_is_a_baseline_not_a_choice(self):
        self.assertIn("naive", F.BASELINES)
        self.assertNotIn("naive", F.AGENT_METHODS)

    def test_promotions_lift_the_forecast_only_on_promotion_days(self):
        units = [10.0] * 200
        promo = list(range(200, 207))
        for i in range(50, 57):
            units[i] = 30.0
        for i in range(120, 127):
            units[i] = 30.0
        promo_history = list(range(50, 57)) + list(range(120, 127)) + promo
        predicted = F.forecast_with_promotions(units, 14, "moving_average",
                                               promo_history)
        self.assertGreater(sum(predicted[:7]), sum(predicted[7:]),
                           "the promotion week should be forecast higher")


class CensoringTests(unittest.TestCase):
    def test_a_gap_inside_steady_selling_is_flagged(self):
        units = [8.0] * 120
        for i in range(60, 68):
            units[i] = 0.0
        flagged = censoring.detect(units)
        self.assertTrue(set(range(60, 68)).issubset(set(flagged)))

    def test_a_discontinued_product_is_not_a_stockout(self):
        """The expensive bug: a SKU that stopped selling eight months ago is not
        waiting on a delivery, and refilling that tail invents a year of demand."""
        units = [8.0] * 300 + [0.0] * 300
        flagged = censoring.detect(units)
        self.assertEqual([i for i in flagged if i >= 300], [])
        repaired, _ = censoring.repair(units)
        self.assertEqual(sum(repaired[300:]), 0.0)

    def test_one_pallet_order_does_not_set_the_imputed_rate(self):
        units = [2.0] * 60 + [1300.0] + [0.0] * 6 + [2.0] * 60
        repaired, flagged = censoring.repair(units)
        self.assertTrue(flagged)
        self.assertLess(max(repaired[61:67]), 50.0,
                        "median, not mean, should set the local rate")

    def test_an_intermittent_series_is_not_all_flagged(self):
        units = []
        for i in range(400):
            units.append(5.0 if i % 9 == 0 else 0.0)
        flagged = censoring.detect(units)
        self.assertLess(len(flagged), 0.2 * len(units))


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.units = [10.0] * 300

    def test_higher_service_never_means_less_stock(self):
        levels = [0.80, 0.90, 0.95, 0.99]
        points = [plan_sku(sku(), self.units, "moving_average",
                           service_level=s).reorder_point for s in levels]
        self.assertEqual(points, sorted(points))

    def test_the_reorder_point_covers_lead_time_plus_the_review_cycle(self):
        plan = plan_sku(sku(lead_time_days=10), self.units, "moving_average",
                        review_days=7, service_level=0.95)
        self.assertGreaterEqual(plan.expected_lead_demand, 10 * 17 * 0.8)

    def test_orders_respect_the_case_pack_and_the_minimum(self):
        plan = plan_sku(sku(case_pack=12, min_order_qty=24), self.units,
                        "moving_average")
        self.assertEqual(plan.order_quantity % 12, 0)
        self.assertGreaterEqual(plan.order_quantity, 24)

    def test_a_sku_that_stopped_selling_is_not_reordered(self):
        dead = [10.0] * 200 + [0.0] * 120
        plan = plan_sku(sku(), dead, "moving_average")
        self.assertEqual(plan.order_quantity, 0)

    def test_the_sanity_band_stops_a_spike_becoming_a_standing_order(self):
        """One 1,300-unit pallet on the last selling day, then nothing for months.
        A last-value forecast turns that pallet into a weekly commitment; the band
        is what a buyer's own judgement would do to it."""
        spiky = [2.0] * 200 + [1300.0] + [0.0] * 100
        plan = plan_sku(sku(), spiky, "naive")
        self.assertTrue(plan.capped)
        self.assertEqual(plan.order_quantity, 0)

    def test_existing_stock_reduces_the_order(self):
        empty = plan_sku(sku(), self.units, "moving_average", on_hand=0)
        stocked = plan_sku(sku(), self.units, "moving_average", on_hand=200)
        self.assertLess(stocked.order_quantity, empty.order_quantity)


class PolicyOutcomeTests(unittest.TestCase):
    """The whole point: serve more demand from less stock."""

    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.truth = generate(days=700, n_skus=45, seed=17)
        cls.results = {}
        for name in ("cover_4w", "agent_95", "agent_95_blind"):
            cls.results[name] = aggregate(
                simulate(cls.dataset, cls.truth, name, start_fraction=0.6))

    def test_the_agent_serves_more_demand_than_a_four_week_cover_rule(self):
        self.assertGreater(self.results["agent_95"]["fill_rate"],
                           self.results["cover_4w"]["fill_rate"])

    def test_and_holds_less_stock_doing_it(self):
        self.assertLess(self.results["agent_95"]["avg_inventory_value"],
                        self.results["cover_4w"]["avg_inventory_value"])

    def test_the_promotion_calendar_earns_its_place(self):
        self.assertGreater(self.results["agent_95"]["fill_rate"],
                           self.results["agent_95_blind"]["fill_rate"])

    def test_every_policy_is_scored_against_demand_it_could_not_see(self):
        served = self.results["agent_95"]["fill_rate"]
        self.assertLess(served, 1.0)
        self.assertGreater(served, 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
