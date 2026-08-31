"""Turn a dataset into a buy list and a short list of things to look at."""

import csv
import json
import os
import time
from collections import Counter

from . import censoring, exceptions
from . import forecast as F
from .policy import plan_sku


def load_positions(path):
    """Optional on-hand/on-order file: sku,on_hand,on_order."""
    if not path:
        return {}
    positions = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            positions[row["sku"]] = (float(row.get("on_hand") or 0),
                                     float(row.get("on_order") or 0))
    return positions


def plan_catalogue(dataset, service_level=0.95, review_days=7, positions=None,
                   repair=True, min_train=90, progress=None):
    positions = positions or {}
    plans, chosen = [], Counter()

    for index, (code, series) in enumerate(sorted(dataset.series.items())):
        sku = dataset.skus[code]
        units = series.units
        if repair:
            units, _ = censoring.repair(units)
        window = sku.lead_time_days + review_days
        best = F.select_method(units, window, min_train=min_train)
        if best is None:
            continue
        on_hand, on_order = positions.get(code, (0.0, 0.0))
        plan = plan_sku(sku, units, best["method"], on_hand=on_hand, on_order=on_order,
                        review_days=review_days, service_level=service_level,
                        min_train=min_train,
                        promo_days=dataset.promotions.get(code))
        plans.append((plan, sku, best))
        chosen[best["method"]] += 1
        if progress and index % progress == 0:
            print("  ...%d of %d" % (index, len(dataset.series)))
    return plans, chosen


def write_outputs(out_dir, dataset, plans, chosen, findings, elapsed):
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "plan.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sku", "description", "method", "lead_time_days", "review_days",
                         "expected_lead_demand", "safety_stock", "reorder_point",
                         "order_quantity", "unit_cost", "order_value", "basis",
                         "cover_error", "capped_by_sanity_band"])
        for plan, sku, best in sorted(plans, key=lambda p: -p[0].order_quantity * p[1].unit_cost):
            writer.writerow([
                plan.sku, sku.description, plan.method, plan.lead_time_days,
                plan.review_days, plan.expected_lead_demand, plan.safety_stock,
                plan.reorder_point, plan.order_quantity, "%.2f" % (sku.unit_cost / 100.0),
                "%.2f" % (plan.order_quantity * sku.unit_cost / 100.0), plan.basis,
                "%.4f" % best["cover_error"], "yes" if plan.capped else "no"])

    with open(os.path.join(out_dir, "exceptions.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["severity", "kind", "sku", "value_at_stake", "summary"])
        for finding in findings:
            writer.writerow([finding.severity, finding.kind, finding.sku,
                             "%.2f" % finding.value, finding.summary])

    order_value = sum(p.order_quantity * s.unit_cost for p, s, _ in plans) / 100.0
    summary = {
        "dataset": dataset.summary(),
        "planned_skus": len(plans),
        "order_value": round(order_value, 2),
        "order_units": sum(p.order_quantity for p, _, _ in plans),
        "methods_chosen": dict(chosen),
        "findings": dict(Counter(f.kind for f in findings)),
        "value_at_stake": round(sum(f.value for f in findings), 2),
        "seconds": round(elapsed, 1),
        "notes": dataset.notes,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True, default=str)

    _write_report(out_dir, dataset, summary, plans, findings)
    return summary


def _write_report(out_dir, dataset, summary, plans, findings):
    info = summary["dataset"]
    lines = ["# Buy plan -- %s" % dataset.name, "",
             "%d SKUs over %d days (%s to %s)." % (info["skus"], info["days"],
                                                   info["start"], info["end"]),
             "", "| | |", "|---|---:|",
             "| SKUs planned | %d |" % summary["planned_skus"],
             "| Units to order | %s |" % "{:,}".format(summary["order_units"]),
             "| Order value | $%s |" % "{:,.2f}".format(summary["order_value"]),
             "| Exceptions | %d |" % len(findings),
             "| Value at stake | $%s |" % "{:,.2f}".format(summary["value_at_stake"]),
             "", "## Method chosen per SKU", "",
             "Selection is per SKU and scored on lead-time cover error, not daily MAE.",
             "", "| method | SKUs |", "|---|---:|"]
    for method, count in sorted(summary["methods_chosen"].items(), key=lambda kv: -kv[1]):
        lines.append("| %s | %d |" % (method, count))

    lines += ["", "## Biggest lines on the buy", "",
              "| SKU | order | value | method |", "|---|---:|---:|---|"]
    for plan, sku, _ in sorted(plans, key=lambda p: -p[0].order_quantity * p[1].unit_cost)[:12]:
        lines.append("| %s %s | %s | $%s | %s |"
                     % (plan.sku, sku.description[:38], "{:,}".format(plan.order_quantity),
                        "{:,.2f}".format(plan.order_quantity * sku.unit_cost / 100.0),
                        plan.method))

    lines += ["", "## Exceptions", ""]
    if not findings:
        lines.append("None.")
    for finding in findings[:25]:
        lines.append("- **%s** `%s` ($%s) -- %s"
                     % (finding.severity, finding.sku,
                        "{:,.0f}".format(finding.value), finding.summary))
    if len(findings) > 25:
        lines.append("- _...%d more in exceptions.csv_" % (len(findings) - 25))

    with open(os.path.join(out_dir, "report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m inventory",
        description="Plan a buy from sales history, and flag what not to trust.")
    ap.add_argument("--source", default="synthetic",
                    choices=["synthetic", "online_retail_ii"])
    ap.add_argument("--out", default="out")
    ap.add_argument("--service-level", type=float, default=0.95)
    ap.add_argument("--review-days", type=int, default=7)
    ap.add_argument("--positions", default=None,
                    help="CSV of sku,on_hand,on_order; assumed empty if omitted")
    ap.add_argument("--no-repair", action="store_true",
                    help="do not repair stockout-censored history before forecasting")
    ap.add_argument("--cache", default="cache", help="online_retail_ii cache directory")
    ap.add_argument("--xlsx", default=None, help="path to online_retail_II.xlsx")
    ap.add_argument("--top", type=int, default=None, help="keep only the top N SKUs")
    ap.add_argument("--days", type=int, default=900, help="synthetic only")
    ap.add_argument("--skus", type=int, default=180, help="synthetic only")
    ap.add_argument("--seed", type=int, default=11, help="synthetic only")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.source == "synthetic":
        from .adapters.synthetic import generate
        dataset, _ = generate(days=args.days, n_skus=args.skus, seed=args.seed)
        if args.top:
            keep = sorted(dataset.series, key=lambda c: -dataset.series[c].total())[:args.top]
            dataset.series = dict((c, dataset.series[c]) for c in keep)
    else:
        from .adapters.online_retail_ii import load_online_retail_ii
        dataset = load_online_retail_ii(xlsx_path=args.xlsx, cache_dir=args.cache,
                                        top_n=args.top)

    started = time.time()
    plans, chosen = plan_catalogue(
        dataset, service_level=args.service_level, review_days=args.review_days,
        positions=load_positions(args.positions), repair=not args.no_repair,
        progress=None if args.quiet else 250)
    findings = exceptions.collect(dataset)
    summary = write_outputs(args.out, dataset, plans, chosen, findings,
                            time.time() - started)

    if not args.quiet:
        print("planned %d SKUs in %.1fs" % (summary["planned_skus"], summary["seconds"]))
        print("  order %s units, $%s"
              % ("{:,}".format(summary["order_units"]),
                 "{:,.2f}".format(summary["order_value"])))
        print("  methods: %s" % ", ".join("%s=%d" % kv for kv in
                                          sorted(summary["methods_chosen"].items(),
                                                 key=lambda kv: -kv[1])))
        print("  %d exceptions, $%s at stake"
              % (len(findings), "{:,.0f}".format(summary["value_at_stake"])))
        print("wrote %s/plan.csv, exceptions.csv, report.md, summary.json" % args.out)
    return 0
