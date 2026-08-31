"""Forecasting daily retail demand.

Nothing here is exotic, and that is deliberate: on intermittent retail series the
simple methods win, and the value is in choosing between them per SKU and in
knowing how wrong each one usually is. A reorder point needs a distribution, not
a number, so every method is paired with the empirical spread of its own past
errors rather than an assumed normal.

Pure standard library -- no numpy -- so the whole thing runs anywhere.
"""

import math
import statistics

WEEK = 7


# -- methods: history (list of floats) -> list of `horizon` forecasts ----------

def naive(history, horizon):
    last = history[-1] if history else 0.0
    return [last] * horizon


def seasonal_naive(history, horizon):
    if len(history) < WEEK:
        return naive(history, horizon)
    return [history[-WEEK + (i % WEEK)] for i in range(horizon)]


def moving_average(history, horizon, window=28):
    window = min(window, len(history)) or 1
    mean = sum(history[-window:]) / float(window)
    return [mean] * horizon


def simple_exponential(history, horizon, alpha=0.2):
    if not history:
        return [0.0] * horizon
    level = history[0]
    for value in history[1:]:
        level = alpha * value + (1 - alpha) * level
    return [level] * horizon


def croston_sba(history, horizon, alpha=0.1):
    """For demand that is mostly zeros.

    Smooths the size of a sale and the gap between sales separately, then divides.
    The Syntetos-Boylan correction removes the bias the original method carries.
    Averaging a series that is 60% zeros, as every other method here does, is how
    slow movers end up under-stocked.
    """
    sizes = [v for v in history if v > 0]
    if not sizes:
        return [0.0] * horizon
    size, gap, since = sizes[0], 1.0, 0
    first = True
    for value in history:
        since += 1
        if value > 0:
            if first:
                first = False
            else:
                size = alpha * value + (1 - alpha) * size
                gap = alpha * since + (1 - alpha) * gap
            since = 0
    rate = (1 - alpha / 2.0) * size / max(gap, 1e-9)
    return [rate] * horizon


def _weekday_indices(history, offset=0):
    """Multiplicative day-of-week shape, relative to the series mean."""
    buckets = [[] for _ in range(WEEK)]
    for i, value in enumerate(history):
        buckets[(i + offset) % WEEK].append(value)
    overall = sum(history) / float(len(history)) if history else 0.0
    if overall <= 0:
        return [1.0] * WEEK
    indices = []
    for bucket in buckets:
        mean = sum(bucket) / float(len(bucket)) if bucket else overall
        indices.append(mean / overall if overall else 1.0)
    scale = sum(indices) / WEEK
    return [i / scale if scale else 1.0 for i in indices]


def seasonal_ses(history, horizon, alpha=0.15, offset=0):
    """Weekly shape stripped out, smoothed level, shape put back."""
    if len(history) < 3 * WEEK:
        return simple_exponential(history, horizon, alpha)
    indices = _weekday_indices(history, offset)
    deseasonalized = [v / indices[(i + offset) % WEEK] if indices[(i + offset) % WEEK] else v
                      for i, v in enumerate(history)]
    level = simple_exponential(deseasonalized, 1, alpha)[0]
    start = len(history) + offset
    return [max(0.0, level * indices[(start + i) % WEEK]) for i in range(horizon)]


def theta(history, horizon, alpha=0.2, offset=0):
    """The Theta method: a smoothed level plus half the long-run drift.

    It won the M3 competition and remains hard to beat on short series. Here it is
    applied to the deseasonalized series so the weekly shape is not smoothed away.
    """
    n = len(history)
    if n < 2 * WEEK:
        return simple_exponential(history, horizon, alpha)
    indices = _weekday_indices(history, offset)
    work = [v / indices[(i + offset) % WEEK] if indices[(i + offset) % WEEK] else v
            for i, v in enumerate(history)]
    level = simple_exponential(work, 1, alpha)[0]
    mean_x = (n - 1) / 2.0
    mean_y = sum(work) / n
    denominator = sum((i - mean_x) ** 2 for i in range(n)) or 1.0
    slope = sum((i - mean_x) * (work[i] - mean_y) for i in range(n)) / denominator
    start = len(history) + offset
    return [max(0.0, (level + 0.5 * slope * (i + 1)) * indices[(start + i) % WEEK])
            for i in range(horizon)]


METHODS = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "moving_average": moving_average,
    "ses": simple_exponential,
    "croston_sba": croston_sba,
    "seasonal_ses": seasonal_ses,
    "theta": theta,
}

# Reference baselines -- what the agent has to beat, not what it may use.
BASELINES = ("naive", "seasonal_naive", "moving_average")

# What the agent may actually choose. `naive` is excluded on purpose: repeating the
# last day is not a forecast of a rate, and on a wholesale file where one Tuesday
# carries a 1,300-unit pallet order it projects that pallet forward every day for
# the whole lead time. It stays available as a baseline to be measured against.
AGENT_METHODS = ("seasonal_naive", "moving_average", "ses", "croston_sba",
                 "seasonal_ses", "theta")


# -- error measures -----------------------------------------------------------

def mae(actual, predicted):
    if not actual:
        return 0.0
    return sum(abs(a - p) for a, p in zip(actual, predicted)) / float(len(actual))


def wape(actual, predicted):
    """Absolute error as a share of actual volume. Survives zero days, which MAPE
    does not -- and retail demand is mostly zero days."""
    total = sum(abs(a) for a in actual)
    if total == 0:
        return 0.0 if not any(predicted) else 1.0
    return sum(abs(a - p) for a, p in zip(actual, predicted)) / total


def seasonal_scale(history, season=WEEK):
    """In-sample seasonal-naive error: the denominator that makes MASE comparable
    across SKUs of wildly different volume."""
    if len(history) <= season:
        return 1.0
    diffs = [abs(history[i] - history[i - season]) for i in range(season, len(history))]
    scale = sum(diffs) / float(len(diffs))
    return scale if scale > 1e-9 else 1.0


def mase(actual, predicted, history, season=WEEK):
    return mae(actual, predicted) / seasonal_scale(history, season)


def bias(actual, predicted):
    if not actual:
        return 0.0
    return sum(p - a for a, p in zip(actual, predicted)) / float(len(actual))


# -- backtesting --------------------------------------------------------------

def rolling_origin(units, horizon, folds=4, min_train=90, step=None):
    """Fold boundaries for evaluating on data the method has not seen.

    Origins walk forward through the series; a method is refit at each one. A
    single train/test split on one date says very little about a policy that has
    to be right every week.
    """
    n = len(units)
    step = step or horizon
    cuts = []
    for k in range(folds, 0, -1):
        cut = n - k * step
        if cut >= min_train and cut + horizon <= n:
            cuts.append(cut)
    return cuts


def evaluate_method(units, method_name, horizon, folds=6, min_train=90):
    """Average error of one method over the rolling origins.

    Reports the standard daily measures and, separately, the one the ordering
    decision actually consumes: how far the total demand over the next lead time
    was from what the method said it would be.
    """
    scores, residuals, actual_totals = [], [], []
    for cut in rolling_origin(units, horizon, folds, min_train):
        history, actual = units[:cut], units[cut:cut + horizon]
        predicted = forecast(history, horizon, method_name, offset=cut % WEEK)
        scores.append({"wape": wape(actual, predicted),
                       "mase": mase(actual, predicted, history),
                       "bias": bias(actual, predicted)})
        residuals.append(sum(actual) - sum(predicted))
        actual_totals.append(sum(actual))
    if not scores:
        return None
    typical = statistics.mean(actual_totals)
    denominator = typical if typical > 1e-9 else 1.0
    return {
        "method": method_name,
        "folds": len(scores),
        "wape": statistics.mean(s["wape"] for s in scores),
        "mase": statistics.mean(s["mase"] for s in scores),
        "bias": statistics.mean(s["bias"] for s in scores),
        "cover_error": statistics.mean(abs(r) for r in residuals) / denominator,
        "cover_bias": statistics.mean(residuals) / denominator,
        "horizon_residuals": residuals,
    }


def select_method(units, horizon, candidates=None, folds=6, min_train=90):
    """Pick the method whose past mistakes on THIS series were smallest -- measured
    on lead-time totals, not on daily error.

    This matters more than it sounds. On a SKU that is 80% zero days, the forecast
    that minimises daily MAE is all zeros: the median day really is zero, so the
    error measure rewards never ordering anything. Ranked that way, `naive` beats
    Croston on exactly the SKUs Croston exists for.

    The number the reorder point consumes is total demand over a lead time, so that
    is what selection is scored on. Daily MASE and WAPE are still reported, because
    they are what a forecasting audience expects to see -- they are just not what
    picks the model.
    """
    candidates = candidates or list(AGENT_METHODS)
    results = [r for r in (evaluate_method(units, name, horizon, folds, min_train)
                           for name in candidates) if r]
    if not results:
        return None
    results.sort(key=lambda r: (round(r["cover_error"], 6), r["mase"]))
    best = results[0]
    best["considered"] = [(r["method"], round(r["cover_error"], 4)) for r in results]
    return best


def forecast(units, horizon, method_name, offset=0):
    method = METHODS[method_name]
    if method_name in ("seasonal_ses", "theta"):
        return method(units, horizon, offset=offset)
    return method(units, horizon)


def promo_lift(units, promo_days):
    """How much more this SKU sells when it is on promotion.

    Measured from its own history, so a SKU that shrugs at a discount gets a lift
    near 1.0 and is not over-ordered for the next one. Capped, because a single
    spectacular week should not set the buy for every promotion afterwards.
    """
    promo = set(i for i in promo_days if i < len(units))
    on = [units[i] for i in promo]
    off = [units[i] for i in range(len(units)) if i not in promo]
    if len(on) < 5 or not off:
        return 1.0
    base = statistics.mean(off)
    if base <= 1e-9:
        return 1.0
    return max(1.0, min(6.0, statistics.mean(on) / base))


def deflate_promotions(units, promo_days):
    """Split a series into an everyday rate and a promotion multiplier.

    The baseline has to be fitted on non-promotion days. Leaving past promotions in
    raises the everyday forecast -- over-ordering on the 340 quiet days to be ready
    for the 25 loud ones. Computed once per plan and reused across every backtest
    fold, both because it is expensive and because a lift that drifts fold to fold
    would make the error distribution meaningless.
    """
    promo = set(promo_days)
    lift = promo_lift(units, promo) if promo else 1.0
    if lift <= 1.01:
        return list(units), 1.0, promo
    return ([units[i] / lift if i in promo else units[i] for i in range(len(units))],
            lift, promo)


def forecast_with_promotions(units, horizon, method_name, promo_days, offset=0):
    deflated, lift, promo = deflate_promotions(units, promo_days)
    return _reinflate(forecast(deflated, horizon, method_name, offset=offset),
                      len(units), lift, promo)


def _reinflate(base, origin, lift, promo):
    if lift <= 1.01:
        return base
    return [base[h] * (lift if (origin + h) in promo else 1.0) for h in range(len(base))]


def lead_time_distribution(units, horizon, method_name, folds=20, min_train=90,
                           step=7, promo_days=None):
    """Mean and empirical spread of total demand over the next `horizon` days.

    Safety stock needs the distribution of demand over a lead time, and the honest
    estimate of that spread is how far this method's own lead-time totals have
    missed on this series before -- not a normal fitted to daily noise, which
    understates every intermittent SKU.
    """
    # One deflation for the whole call: the lift is a property of the SKU, not of
    # the fold, and recomputing it per fold was most of the cost of a plan.
    deflated, lift, promo = deflate_promotions(units, promo_days or ())
    point = _reinflate(forecast(deflated, horizon, method_name,
                                offset=len(units) % WEEK), len(units), lift, promo)
    expected = sum(point)
    errors = []
    # Origins step weekly rather than by a whole horizon: a safety stock set from
    # the 95th percentile of six numbers is really just the worst of six, which is
    # why such a policy stops responding when you ask it for a higher service level.
    for cut in rolling_origin(units, horizon, folds, min_train, step=step):
        actual = units[cut:cut + horizon]
        predicted = _reinflate(forecast(deflated[:cut], horizon, method_name,
                                        offset=cut % WEEK), cut, lift, promo)
        errors.append(sum(actual) - sum(predicted))
    if len(errors) < 2:
        spread = math.sqrt(max(expected, 1.0))       # Poisson fallback
        return {"expected": expected, "errors": errors, "sigma": spread, "daily": point}
    return {"expected": expected, "errors": sorted(errors),
            "sigma": statistics.pstdev(errors) or math.sqrt(max(expected, 1.0)),
            "daily": point}


def quantile(sorted_values, q):
    if not sorted_values:
        return 0.0
    position = q * (len(sorted_values) - 1)
    low = int(math.floor(position))
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight
