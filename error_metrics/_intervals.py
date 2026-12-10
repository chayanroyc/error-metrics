"""Bootstrap intervals for ``ErrorMetrics.get_metrics(ci=...)`` (private module).

The caller supplies ``evaluate(idx)``, which returns the metric values (one per target) on the
kept pairs at the integer indices ``idx``. This module draws the resamples, counts the undefined
values and forms the interval. It imports nothing from the package, so ``core`` can import it.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

UNDEFINED_SHARE_WARNING = 0.10  # warn when more than this share of resamples is undefined for a value


@dataclass(frozen=True)
class Interval:
    """The interval of one value. ``n_undefined`` counts the resamples in which the value was undefined."""

    low: float
    high: float
    n_undefined: int


def percentile_bounds(values, level):
    """(low, high) at the two tails of ``level`` from the finite values, or (nan, nan) when none is finite."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan, np.nan
    return (float(np.quantile(finite, (1 - level) / 2)),
            float(np.quantile(finite, (1 + level) / 2)))


def bca_bounds(values, point, jackknife, level):
    """(low, high, note) by the bias-corrected and accelerated method of Efron (1987).

    ``values`` are the resampled values, ``point`` the value on the full data and ``jackknife`` the
    leave-one-out values. z0 is the normal quantile of the share of resamples below ``point``, with
    resamples equal to ``point`` counted half. The
    acceleration a is the skewness of the jackknife values, Efron's formula with the 1/6 factor. The
    limits are the percentiles at Phi(z0 + (z0 + z) / (1 - a (z0 + z))) for z the normal quantiles of
    the two tails. A note explains each case that gives NaN.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan, np.nan, "the value is undefined in every resample"
    if not np.all(np.isfinite(jackknife)):
        return np.nan, np.nan, "a leave-one-out value is undefined"
    # Ties count half, as in scipy: resamples equal to the estimate do not move the correction.
    share = (np.count_nonzero(finite < point) + 0.5 * np.count_nonzero(finite == point)) / finite.size
    if share <= 0 or share >= 1:
        return np.nan, np.nan, "every resample lies on one side of the estimate, so the bias correction is undefined"
    z0 = float(ndtri(share))
    d = jackknife.mean() - jackknife
    spread = float(np.sum(d ** 2))
    # Equal leave-one-out values have no skew, so the acceleration is 0.
    a = 0.0 if spread == 0 else float(np.sum(d ** 3)) / (6 * spread ** 1.5)
    limits = []
    for z in (ndtri((1 - level) / 2), ndtri((1 + level) / 2)):
        denominator = 1 - a * (z0 + z)
        if denominator <= 0:
            return np.nan, np.nan, "the acceleration is too large for a limit to be defined"
        limits.append(float(ndtr(z0 + (z0 + z) / denominator)))
    return (float(np.quantile(finite, limits[0])), float(np.quantile(finite, limits[1])), None)


def _join(names):
    """'A', 'A and B' or 'A, B and C'."""
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def interval_table(points, evaluate, sampler, rng, n_boot, level, method, n_kept, labels):
    """Intervals for every target, and the notes for the cases that gave none.

    ``points`` holds the value of each target on the full data, ``labels`` its name. Returns
    (list of Interval, list of notes, list of labels whose undefined share is above the warning level).
    """
    n_targets = len(points)
    draws = np.full((n_boot, n_targets), np.nan)
    for b in range(n_boot):
        draws[b] = evaluate(sampler(rng))
    jackknife = None
    if method == "bca":
        jackknife = np.empty((n_kept, n_targets))
        everything = np.arange(n_kept)
        for i in range(n_kept):
            jackknife[i] = evaluate(np.delete(everything, i))
    intervals, notes, too_many, undefined = [], [], [], {}
    for t in range(n_targets):
        column = draws[:, t]
        n_undefined = int(np.isnan(column).sum())
        if not np.isfinite(points[t]):
            intervals.append(Interval(np.nan, np.nan, n_undefined))
            notes.append(f"{labels[t]} is undefined for the full data, so it has no interval.")
            continue
        if method == "bca":
            low, high, why = bca_bounds(column, points[t], jackknife[:, t], level)
            if why is not None:
                notes.append(f"{labels[t]}: no BCa interval, {why}. Use method='percentile'.")
        else:
            low, high = percentile_bounds(column, level)
        intervals.append(Interval(float(low), float(high), n_undefined))
        if n_undefined:
            undefined.setdefault(n_undefined, []).append(labels[t])
            if n_undefined / n_boot > UNDEFINED_SHARE_WARNING:
                too_many.append(labels[t])
    for count, names in undefined.items():  # one note per count, so tied values share a line
        if count == n_boot:
            notes.append(f"Undefined in every resample: {_join(names)}. Their intervals are NaN.")
        else:
            notes.append(f"Undefined in {count} of {n_boot} resamples: {_join(names)}. Their intervals use the other "
                         f"{n_boot - count} resamples.")
    return intervals, notes, too_many
