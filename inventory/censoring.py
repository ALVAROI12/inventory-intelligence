"""Recovering demand that was never allowed to happen.

A POS records sales, not demand. On a day a SKU is out of stock the two are not
the same, and the difference is invisible in every transaction log ever exported.
Train a forecaster on that history and it learns the retailer's own stockouts as
if they were customer behaviour: it forecasts low, orders short, and creates the
next stockout. The error compounds in one direction.

There is no inventory column to consult, so the detector works from the shape of
the series. For a SKU that sells on 70% of days, four consecutive zeros has a
probability of about one in a hundred and twenty; a week of them is not
intermittency, it is an empty shelf. Runs that improbable are flagged, and the
days inside them are refilled with the rate the SKU was running at either side.

Deliberately conservative: a false flag invents demand and inflates stock, so the
threshold is set to miss some real stockouts rather than to imagine any.
"""

import statistics


def _runs_of_zeros(units):
    runs, start = [], None
    for i, value in enumerate(units):
        if value <= 0:
            if start is None:
                start = i
        elif start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(units)))
    return runs


def _local_rate(units, start, end, window=28):
    """Typical daily units either side of a run, ignoring the run itself.

    Median, not mean. This is a wholesale file: one 1,300-unit pallet order sitting
    next to a gap would otherwise set the whole gap's imputed demand to 1,300 a day.
    """
    before = [u for u in units[max(0, start - window):start] if u > 0]
    after = [u for u in units[end:end + window] if u > 0]
    neighbours = before + after
    if not neighbours:
        return 0.0
    return statistics.median(neighbours)


def detect(units, alpha=0.005, min_run=3, max_run=28, min_rate=1.0, warmup=14):
    """Indices whose zero is more likely an empty shelf than a quiet day.

    `max_run` is the important one. A product that has sold nothing for eight
    months is not waiting on a delivery -- it has been delisted, or the supplier is
    gone. Treating that as censored demand and refilling it invents an entire
    year of sales for something nobody can buy, and the buy plan follows. Runs
    longer than a month are left alone and surface as dead stock instead.
    """
    if len(units) < 30:
        return []
    selling_days = sum(1 for u in units if u > 0)
    if selling_days < 10:
        return []
    p_zero = 1.0 - selling_days / float(len(units))
    p_zero = min(max(p_zero, 1e-6), 0.999)

    flagged = []
    for start, end in _runs_of_zeros(units):
        length = end - start
        if length < min_run or length > max_run or start < warmup:
            continue
        # A SKU that never sells consecutively has no surprising run length.
        if p_zero ** length > alpha:
            continue
        if _local_rate(units, start, end) < min_rate:
            continue
        flagged.extend(range(start, end))
    return flagged


def repair(units, flagged=None, **kwargs):
    """Return a copy of the series with flagged days refilled at the local rate.

    Only runs the detector flagged are touched; a long dead tail is left as the
    zeros it really is.
    """
    flagged = detect(units, **kwargs) if flagged is None else flagged
    if not flagged:
        return list(units), []
    repaired = list(units)
    marked = set(flagged)
    for start, end in _runs_of_zeros(units):
        if start not in marked:
            continue
        rate = _local_rate(units, start, end)
        for i in range(start, end):
            if i in marked:
                repaired[i] = rate
    return repaired, flagged


def score(flagged, truth_days, series_length):
    """Precision and recall against known stockout days."""
    flagged, truth = set(flagged), set(truth_days)
    hits = len(flagged & truth)
    precision = hits / float(len(flagged)) if flagged else 1.0
    recall = hits / float(len(truth)) if truth else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {"flagged": len(flagged), "truth": len(truth), "hits": hits,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4)}
