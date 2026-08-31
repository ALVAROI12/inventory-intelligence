"""UCI Online Retail II -- a real, public, and genuinely dirty transaction log.

Two years of a UK gift wholesaler: 1,067,371 lines, Dec 2009 to Dec 2011. It is
useful here precisely because it has not been cleaned. Cancellations appear as
negative quantities on their own invoices, the stock code column carries postage,
bank charges and manual adjustments alongside products, and prices include zeros
and negatives. Every rule below is applied and counted, so the cleaning is a
reported artifact rather than a silent assumption.

Download (no account needed):
    https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip
"""

import csv
import datetime as dt
import json
import os
import re
from collections import Counter, defaultdict

from ..schema import Dataset, DemandSeries, Sku

# Codes that are not products. The gift-voucher codes are lowercase in the file.
NON_PRODUCT_CODES = {
    "POST", "DOT", "C2", "M", "BANK CHARGES", "AMAZONFEE", "S", "D", "CRUK",
    "ADJUST", "ADJUST2", "TEST001", "TEST002", "PADS", "B", "GIFT",
}
NON_PRODUCT_PREFIXES = ("GIFT_", "TEST", "BANK")
PRODUCT_CODE = re.compile(r"^[0-9]{4,6}[A-Z]{0,3}$")

# The dataset has no cost or lead time. These are stated assumptions, not data.
ASSUMED_MARGIN = 0.42
ASSUMED_LEAD_TIME_DAYS = 14


def _normalize_code(value):
    if value is None:
        return None
    return str(value).strip().upper()


def _is_product(code):
    if not code or code in NON_PRODUCT_CODES:
        return False
    if any(code.startswith(prefix) for prefix in NON_PRODUCT_PREFIXES):
        return False
    return bool(PRODUCT_CODE.match(code))


def _cents(price):
    try:
        return int(round(float(price) * 100))
    except (TypeError, ValueError):
        return None


def stream_rows(xlsx_path):
    """Yield raw rows from both year sheets without loading the workbook."""
    try:
        import openpyxl
    except ImportError:
        raise RuntimeError("reading the .xlsx needs openpyxl: pip install openpyxl")

    workbook = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
            rows = sheet.iter_rows(values_only=True)
            next(rows, None)  # header
            for row in rows:
                yield row
    finally:
        workbook.close()


def clean(xlsx_path):
    """Apply the cleaning rules once, counting every row they touch."""
    counts = Counter()
    daily = defaultdict(float)          # (sku, date) -> units
    revenue = defaultdict(int)          # (sku, date) -> cents
    descriptions = defaultdict(Counter)
    prices = defaultdict(list)
    dates = []

    for row in stream_rows(xlsx_path):
        counts["rows_read"] += 1
        invoice, code, description, quantity, when, price = row[0], row[1], row[2], row[3], row[4], row[5]

        code = _normalize_code(code)
        if not _is_product(code):
            counts["dropped_not_a_product"] += 1
            continue
        if when is None or quantity is None:
            counts["dropped_missing_date_or_quantity"] += 1
            continue

        price_cents = _cents(price)
        if price_cents is None:
            counts["dropped_unparseable_price"] += 1
            continue
        if price_cents < 0:
            counts["dropped_negative_price"] += 1
            continue
        if price_cents == 0:
            # Free-of-charge lines are real movement but not demand signal.
            counts["dropped_zero_price"] += 1
            continue

        cancelled = str(invoice or "").strip().upper().startswith("C")
        quantity = float(quantity)
        if cancelled or quantity < 0:
            counts["returns_netted"] += 1
        if abs(quantity) > 10000:
            counts["dropped_absurd_quantity"] += 1
            continue

        date = when.date() if isinstance(when, dt.datetime) else when
        dates.append(date)
        daily[(code, date)] += quantity
        revenue[(code, date)] += int(round(quantity * price_cents))
        if description:
            descriptions[code][str(description).strip()] += 1
        if quantity > 0:
            prices[code].append(price_cents)
        counts["rows_kept"] += 1

    return {"daily": daily, "revenue": revenue, "descriptions": descriptions,
            "prices": prices, "counts": counts,
            "start": min(dates) if dates else None, "end": max(dates) if dates else None}


def _cache_paths(cache_dir):
    return (os.path.join(cache_dir, "or2_skus.csv"),
            os.path.join(cache_dir, "or2_daily.csv"),
            os.path.join(cache_dir, "or2_cleaning.json"))


def _write_cache(cache_dir, cleaned):
    os.makedirs(cache_dir, exist_ok=True)
    sku_path, daily_path, counts_path = _cache_paths(cache_dir)
    with open(counts_path, "w") as fh:
        json.dump(dict(cleaned["counts"]), fh, indent=2, sort_keys=True)
    with open(sku_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sku", "description", "unit_price_cents"])
        for code, counter in sorted(cleaned["descriptions"].items()):
            observed = sorted(cleaned["prices"].get(code, []))
            median = observed[len(observed) // 2] if observed else 0
            writer.writerow([code, counter.most_common(1)[0][0], median])
    with open(daily_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sku", "date", "units", "revenue_cents"])
        for (code, date), units in sorted(cleaned["daily"].items()):
            writer.writerow([code, date.isoformat(), "%.2f" % units,
                             cleaned["revenue"][(code, date)]])
    return sku_path, daily_path


def _read_cache(cache_dir):
    sku_path, daily_path, counts_path = _cache_paths(cache_dir)
    if not (os.path.exists(sku_path) and os.path.exists(daily_path)):
        return None
    counts = Counter()
    if os.path.exists(counts_path):
        with open(counts_path) as fh:
            counts.update(json.load(fh))
    facts, daily, revenue, dates = {}, defaultdict(float), defaultdict(int), []
    with open(sku_path) as fh:
        for row in csv.DictReader(fh):
            facts[row["sku"]] = (row["description"], int(row["unit_price_cents"]))
    with open(daily_path) as fh:
        for row in csv.DictReader(fh):
            date = dt.date(*[int(x) for x in row["date"].split("-")])
            daily[(row["sku"], date)] += float(row["units"])
            revenue[(row["sku"], date)] += int(row["revenue_cents"])
            dates.append(date)
    return {"facts": facts, "daily": daily, "revenue": revenue,
            "start": min(dates), "end": max(dates), "counts": counts}


def load_online_retail_ii(xlsx_path=None, cache_dir="cache", min_selling_days=60,
                          top_n=None, rebuild=False):
    """Load the dataset as daily demand per SKU.

    The .xlsx takes minutes to stream, so the cleaned result is cached as CSV and
    reused. `min_selling_days` drops SKUs with too little history to forecast or
    to judge a forecast by.
    """
    cached = None if rebuild else _read_cache(cache_dir)
    if cached is None:
        if not xlsx_path or not os.path.exists(xlsx_path):
            raise RuntimeError(
                "no cache in %s and no .xlsx given. Download online+retail+ii.zip "
                "from the UCI archive and pass the extracted path." % cache_dir)
        cleaned = clean(xlsx_path)
        _write_cache(cache_dir, cleaned)
        cached = _read_cache(cache_dir)
        cached["counts"] = cleaned["counts"]

    start, end = cached["start"], cached["end"]
    span = (end - start).days + 1

    by_sku = defaultdict(list)
    for (code, date), units in cached["daily"].items():
        by_sku[code].append((date, units, cached["revenue"][(code, date)]))

    series, skus = {}, {}
    for code, rows in by_sku.items():
        selling_days = sum(1 for _, units, _ in rows if units > 0)
        if selling_days < min_selling_days:
            continue
        demand = DemandSeries(code, start, [0.0] * span, [0] * span)
        for date, units, money in rows:
            index = (date - start).days
            demand.units[index] += max(0.0, units)   # returns net the day's demand
            demand.revenue[index] += money
        series[code] = demand
        description, price = cached["facts"].get(code, (code, 0))
        skus[code] = Sku(sku=code, description=description, unit_price=price,
                         unit_cost=int(round(price * (1 - ASSUMED_MARGIN))),
                         lead_time_days=ASSUMED_LEAD_TIME_DAYS)

    if top_n:
        ranked = sorted(series, key=lambda c: -series[c].total())[:top_n]
        series = dict((c, series[c]) for c in ranked)
        skus = dict((c, skus[c]) for c in ranked)

    return Dataset(name="online_retail_ii", skus=skus, series=series, start=start,
                   end=end, notes={"cleaning": dict(cached["counts"]),
                                   "assumptions": {
                                       "unit_cost": "price x (1 - %.2f); the file has "
                                                    "no cost column" % ASSUMED_MARGIN,
                                       "lead_time_days": ASSUMED_LEAD_TIME_DAYS,
                                   }})
