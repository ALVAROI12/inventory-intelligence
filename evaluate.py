#!/usr/bin/env python3
"""Measure the agent against the rules a small operator would actually use.

    python3 evaluate.py --seeds 11 23 47 --skus 120

Three things are reported, because a forecast score alone tells a buyer nothing:

  1. Forecast accuracy against the standard baselines, on lead-time cover error.
  2. The service-versus-inventory frontier. A policy is only better if it serves
     more demand from less stock -- matching one number while ignoring the other
     is how inventory projects get sold and then quietly abandoned.
  3. Whether the stockout detector finds the days the retailer's own history hid.
"""

import argparse
import json
import statistics

from inventory import censoring
from inventory import forecast as F
from inventory.adapters.synthetic import generate
from inventory.simulate import aggregate, simulate

POLICIES = ("cover_2w", "cover_3w", "cover_4w", "cover_6w", "cover_8w",
            "naive_reorder", "agent_95_blind", "agent_95_raw",
            "agent_90", "agent_95", "agent_98", "agent_99")


def forecast_scores(dataset, horizon=21):
    """Agent selection versus each fixed baseline, on the same series."""
    rows = {}
    for name in F.BASELINES:
        errors = []
        for series in dataset.series.values():
            result = F.evaluate_method(series.units, name, horizon)
            if result:
                errors.append(result["cover_error"])
        if errors:
            rows[name] = statistics.mean(errors)

    chosen, agent_errors = {}, []
    for series in dataset.series.values():
        best = F.select_method(series.units, horizon)
        if best:
            agent_errors.append(best["cover_error"])
            chosen[best["method"]] = chosen.get(best["method"], 0) + 1
    rows["agent (per-SKU selection)"] = statistics.mean(agent_errors)
    return rows, chosen


def censoring_score(dataset, truth):
    flagged_total = truth_total = hits = 0
    for code, series in dataset.series.items():
        flagged = set(censoring.detect(series.units))
        hidden = set(i for i in truth.stockout_days[code]
                     if series.units[i] <= 0 and truth.true_demand[code][i] > 0)
        flagged_total += len(flagged)
        truth_total += len(hidden)
        hits += len(flagged & hidden)
    precision = hits / float(flagged_total) if flagged_total else 1.0
    recall = hits / float(truth_total) if truth_total else 1.0
    return {"flagged": flagged_total, "hidden_days": truth_total, "hits": hits,
            "precision": round(precision, 3), "recall": round(recall, 3)}


def run_seed(seed, days, skus, start_fraction):
    dataset, truth = generate(days=days, n_skus=skus, seed=seed)
    policies = {}
    for name in POLICIES:
        summary = aggregate(simulate(dataset, truth, name, start_fraction=start_fraction))
        policies[name] = summary
    accuracy, chosen = forecast_scores(dataset)
    return {"seed": seed, "policies": policies, "forecast": accuracy,
            "methods_chosen": chosen, "censoring": censoring_score(dataset, truth)}


def render_policies(runs):
    names = POLICIES
    out = ["POLICY FRONTIER  (mean of %d period%s; fill rate against true demand, "
           "inventory at cost)" % (len(runs), "" if len(runs) == 1 else "s"), "",
           "  %-16s %8s %14s %14s" % ("policy", "fill", "inventory $", "lost sales $")]
    for name in names:
        fill = statistics.mean(r["policies"][name]["fill_rate"] for r in runs)
        value = statistics.mean(r["policies"][name]["avg_inventory_value"] for r in runs)
        lost = statistics.mean(r["policies"][name]["lost_revenue"] for r in runs)
        marker = "  <-- agent" if name.startswith("agent_9") and "_" not in name[6:] else ""
        out.append("  %-16s %8.3f %14s %14s%s"
                   % (name, fill, "{:,.0f}".format(value), "{:,.0f}".format(lost), marker))
    return "\n".join(out)


def render_forecast(runs):
    keys = list(runs[0]["forecast"])
    out = ["", "FORECAST ACCURACY  (lead-time cover error, lower is better)", ""]
    for key in keys:
        value = statistics.mean(r["forecast"][key] for r in runs)
        out.append("  %-28s %.3f" % (key, value))
    chosen = {}
    for run in runs:
        for method, count in run["methods_chosen"].items():
            chosen[method] = chosen.get(method, 0) + count
    out.append("  methods the agent picked: %s"
               % ", ".join("%s=%d" % kv for kv in sorted(chosen.items(),
                                                         key=lambda kv: -kv[1])))
    return "\n".join(out)


def render_censoring(runs):
    precision = statistics.mean(r["censoring"]["precision"] for r in runs)
    recall = statistics.mean(r["censoring"]["recall"] for r in runs)
    hidden = sum(r["censoring"]["hidden_days"] for r in runs)
    return ("\nSTOCKOUT DETECTION  (days the sales history hid)\n\n"
            "  %d hidden day(s) across the runs; precision %.3f, recall %.3f"
            % (hidden, precision, recall))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 47])
    ap.add_argument("--days", type=int, default=900)
    ap.add_argument("--skus", type=int, default=120)
    ap.add_argument("--start-fraction", type=float, default=0.6)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    runs = []
    for seed in args.seeds:
        runs.append(run_seed(seed, args.days, args.skus, args.start_fraction))
        print("  ...seed %d done" % seed)
    print()
    print(render_policies(runs))
    print(render_forecast(runs))
    print(render_censoring(runs))

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(runs, fh, indent=2, default=str)
        print("\nwrote %s" % args.json)


if __name__ == "__main__":
    main()
