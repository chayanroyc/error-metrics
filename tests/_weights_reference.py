"""Exact (Fraction) reference formulas of the weighted metrics that need no sqrt, log or arctan.

Each reference is written from the definition of the metric (its docstring), not from the library code,
with weights as multiplicities: a weighted mean is ``sum(w f) / sum(w)``, a weighted variance is
``sum(w (x - mean)^2) / sum(w)`` (population form), and a metric that skips points (observation 0, ...)
averages over the points it keeps. A reference returns None where the metric is undefined for the data.

A metric whose value contains a square root is compared through its square: the reference of RMSE is the
MSE formula and ``SQUARED`` lists the metrics whose library value has to be squared first.

A tuple metric whose components are all rational (``TUPLES``) has a reference that returns a tuple, with None
for a component that is undefined for the data.

``REFERENCES[abbr] = (function, kinds)``. ``function(pred, obs, w, **arguments)`` takes three lists of
Fractions and returns a Fraction or None. ``kinds`` names the data kinds the metric accepts (see ``DATASETS``).
"""
from fractions import Fraction
from math import lcm

F = Fraction


def _wsum(w, values):
    return sum((wi * v for wi, v in zip(w, values)), F(0))


def _wmean(w, values):
    total = sum(w, F(0))
    return _wsum(w, values) / total if total else None


def _subset(w, values, keep):
    """The weights and values at the positions where keep is True."""
    return [wi for wi, k in zip(w, keep) if k], [v for v, k in zip(values, keep) if k]


def _mean_where(w, values, keep):
    """Weighted mean over the points where keep is True, with the weights renormalised over them."""
    if not any(keep):
        return None
    ws, vs = _subset(w, values, keep)
    return _wmean(ws, vs)


def _moments(p, o, w):
    """(mean pred, mean obs, var pred, var obs, cov) of the weighted pairs."""
    pm, om = _wmean(w, p), _wmean(w, o)
    vp = _wmean(w, [(x - pm) ** 2 for x in p])
    vo = _wmean(w, [(y - om) ** 2 for y in o])
    cov = _wmean(w, [(x - pm) * (y - om) for x, y in zip(p, o)])
    return pm, om, vp, vo, cov


def _diff(p, o):
    return [x - y for x, y in zip(p, o)]


def _enough(p):
    return len(p) >= 2


# ---- bias ----

def mb(p, o, w):
    return _wmean(w, _diff(p, o))


def crm(p, o, w):
    pm, om = _wmean(w, p), _wmean(w, o)
    if om == 0 or pm * om < 0:
        return None
    return (_wsum(w, p) - _wsum(w, o)) / _wsum(w, o)


def mbf(p, o, w):
    pm, om = _wmean(w, p), _wmean(w, o)
    return pm / om if pm > 0 and om > 0 else None


def mbd(p, o, w):
    om = _wmean(w, o)
    return None if om == 0 else 100 * _wmean(w, _diff(p, o)) / om


def fbch(p, o, w):
    pm, om = _wmean(w, p), _wmean(w, o)
    return None if pm + om == 0 else (om - pm) / (F(1, 2) * (om + pm))


def mnb(p, o, w, scale=1):
    keep = [y != 0 for y in o]
    if not any(keep):
        return None
    return scale * _mean_where(w, [(x - y) / y if y != 0 else F(0) for x, y in zip(p, o)], keep)


def mpe(p, o, w):
    return mnb(p, o, w, scale=100)


def nmbf(p, o, w):
    pm, om = _wmean(w, p), _wmean(w, o)
    if pm == 0 or om == 0 or pm * om < 0:
        return None
    return abs(pm) / abs(om) - 1 if abs(pm) >= abs(om) else 1 - abs(om) / abs(pm)


def sd_squared(p, o, w):
    """The square of SD: (100 * residual standard deviation / mean(obs))^2, population form."""
    om = _wmean(w, o)
    if om == 0:
        return None
    d = _diff(p, o)
    dm = _wmean(w, d)
    return 100 ** 2 * _wmean(w, [(x - dm) ** 2 for x in d]) / om ** 2


def fb(p, o, w):
    s = [x + y for x, y in zip(p, o)]
    if any(v == 0 for v in s):
        return None
    return 2 * _wmean(w, [d / v for d, v in zip(_diff(p, o), s)])


def mfb(p, o, w):
    if any(x < 0 for x in p) or any(y < 0 for y in o):
        return None
    s = [x + y for x, y in zip(p, o)]
    return 2 * _wmean(w, [d / v if v != 0 else F(0) for d, v in zip(_diff(p, o), s)])


def mfe(p, o, w):
    if any(x < 0 for x in p) or any(y < 0 for y in o):
        return None
    s = [x + y for x, y in zip(p, o)]
    return 2 * _wmean(w, [abs(d) / v if v != 0 else F(0) for d, v in zip(_diff(p, o), s)])


def fae(p, o, w):
    s = [x + y for x, y in zip(p, o)]
    if any(v == 0 for v in s):
        return None
    return 2 * _wmean(w, [abs(d) / v for d, v in zip(_diff(p, o), s)])


# ---- errors ----

def mae(p, o, w):
    return _wmean(w, [abs(d) for d in _diff(p, o)])


def mse(p, o, w):
    return _wmean(w, [d * d for d in _diff(p, o)])


def mad(p, o, w):
    om = _wmean(w, o)
    return None if om == 0 else 100 * mae(p, o, w) / om


def rmsd_squared(p, o, w):
    """The square of RMSD: (100 sqrt(MSE) / mean(obs))^2."""
    om = _wmean(w, o)
    return None if om == 0 else 100 ** 2 * mse(p, o, w) / om ** 2


def crmse_squared(p, o, w):
    pm, om = _wmean(w, p), _wmean(w, o)
    return _wmean(w, [((x - pm) - (y - om)) ** 2 for x, y in zip(p, o)])


def nmaep_1(p, o, w):
    """NMAEp with p = 1: the mean absolute error over the absolute observation mean."""
    om = _wmean(w, o)
    return None if om == 0 else mae(p, o, w) / abs(om)


def pinball(p, o, w, alpha):
    a = F(alpha)
    return _wmean(w, [-a * d if d < 0 else (1 - a) * d for d in _diff(p, o)])


def std_squared(p, o, w):
    return _moments(p, o, w)[3]


# ---- relative ----

def mape(p, o, w):
    keep = [y != 0 for y in o]
    if not any(keep):
        return None
    return 100 * _mean_where(w, [abs(x - y) / abs(y) if y != 0 else F(0) for x, y in zip(p, o)], keep)


def re(p, o, w):
    value = mape(p, o, w)
    return None if value is None else value / 100


def smape(p, o, w):
    denominator = [(abs(y) + abs(x)) / 2 for x, y in zip(p, o)]
    keep = [v != 0 for v in denominator]
    if not any(keep):
        return None
    return 100 * _mean_where(w, [abs(x - y) / v if v != 0 else F(0) for x, y, v in zip(p, o, denominator)], keep)


def mspe(p, o, w):
    keep = [y != 0 for y in o]
    if not any(keep):
        return None
    return _mean_where(w, [(100 * (x - y) / y) ** 2 if y != 0 else F(0) for x, y in zip(p, o)], keep)


def mrae(p, o, w):
    om = _wmean(w, o)
    keep = [y != om for y in o]
    if not any(keep):
        return None
    return _mean_where(w, [abs(x - y) / abs(y - om) if y != om else F(0) for x, y in zip(p, o)], keep)


def nmse(p, o, w):
    pm, om = _wmean(w, p), _wmean(w, o)
    return None if pm == 0 or om == 0 else mse(p, o, w) / (pm * om)


def rae(p, o, w):
    om = _wmean(w, o)
    denominator = _wsum(w, [abs(y - om) for y in o])
    return None if denominator == 0 else _wsum(w, [abs(d) for d in _diff(p, o)]) / denominator


def lce(p, o, w):
    value = rae(p, o, w)
    return None if value is None else 1 - value


def _ratio_share(p, o, w, lo, hi):
    """Share of the weight on points with obs / pred in [lo, hi]; (0, 0) is a hit, one zero a miss.

    The ratio is the float quotient and the bounds are floats, as the metric defines them.
    """
    hits = []
    for x, y in zip(p, o):
        if x == 0 and y == 0:
            hits.append(F(1))
        elif x == 0 or y == 0:
            hits.append(F(0))
        else:
            hits.append(F(1) if lo <= float(y) / float(x) <= hi else F(0))
    return _wmean(w, hits)


def fac2(p, o, w):
    return _ratio_share(p, o, w, 0.5, 2.0)


def a10(p, o, w):
    return _ratio_share(p, o, w, 1 - 0.10, 1 + 0.10)


def a20(p, o, w):
    return _ratio_share(p, o, w, 1 - 0.20, 1 + 0.20)


def aindex(p, o, w, tolerance=0.20):
    return _ratio_share(p, o, w, 1 - tolerance, 1 + tolerance)


# ---- efficiency and correlation ----

def _squared_error_ratio(p, o, w):
    om = _wmean(w, o)
    total = _wsum(w, [(y - om) ** 2 for y in o])
    return None if total == 0 else _wsum(w, [d * d for d in _diff(p, o)]) / total


def relse(p, o, w):
    return _squared_error_ratio(p, o, w)


def nse(p, o, w):
    ratio = _squared_error_ratio(p, o, w)
    return None if ratio is None else 1 - ratio


def nnse(p, o, w):
    value = nse(p, o, w)
    return None if value is None or 2 - value == 0 else 1 / (2 - value)


def r2(p, o, w):
    if not _enough(p):
        return None
    pm, om, vp, vo, cov = _moments(p, o, w)
    return None if vp == 0 or vo == 0 else cov ** 2 / (vp * vo)


def sbf(p, o, w):
    pm, om, vp, vo, cov = _moments(p, o, w)
    return None if vo == 0 else cov / vo


def ev(p, o, w):
    pm, om, vp, vo, cov = _moments(p, o, w)
    if vo == 0:
        return None
    d = _diff(p, o)
    dm = _wmean(w, d)
    return 1 - _wmean(w, [(x - dm) ** 2 for x in d]) / vo


def vaf(p, o, w):
    value = ev(p, o, w)
    return None if value is None else 100 * value


def lccc(p, o, w):
    pm, om, vp, vo, cov = _moments(p, o, w)
    denominator = vp + vo + (pm - om) ** 2
    return None if denominator == 0 else 2 * cov / denominator


def lambda_(p, o, w):
    pm, om, vp, vo, cov = _moments(p, o, w)
    if cov < 0:
        return F(0)
    denominator = vp + vo + (pm - om) ** 2
    return F(1) if denominator == 0 else 1 - mse(p, o, w) / denominator


def wia(p, o, w):
    om = _wmean(w, o)
    denominator = _wsum(w, [(abs(x - om) + abs(y - om)) ** 2 for x, y in zip(p, o)])
    return None if denominator == 0 else 1 - _wsum(w, [d * d for d in _diff(p, o)]) / denominator


def wiar(p, o, w):
    om = _wmean(w, o)
    a = _wsum(w, [abs(d) for d in _diff(p, o)])
    b = 2 * _wsum(w, [abs(y - om) for y in o])
    if b == 0 or a == 0:
        return None
    return 1 - a / b if a <= b else b / a - 1


def rd(p, o, w):
    om = _wmean(w, o)
    if om == 0 or any(y == 0 for y in o):
        return None
    numerator = _wsum(w, [(d / y) ** 2 for d, y in zip(_diff(p, o), o)])
    denominator = _wsum(w, [((abs(x - om) + abs(y - om)) / om) ** 2 for x, y in zip(p, o)])
    return None if denominator == 0 else 1 - numerator / denominator


def ci_squared(p, o, w):
    """The square of CI: CI = R * WIA, so CI^2 = R^2 * WIA^2."""
    value, index = r2(p, o, w), wia(p, o, w)
    return None if value is None or index is None else value * index ** 2


def gt_criteria(p, o, w):
    """(R^2, k, k', R0^2, R0'^2) with y the observation and yt the prediction (Golbraikh and Tropsha)."""
    pm, om, vp, vo, cov = _moments(p, o, w)
    sxy = _wsum(w, [x * y for x, y in zip(p, o)])
    syy = _wsum(w, [y * y for y in o])
    stt = _wsum(w, [x * x for x in p])
    s_y = _wsum(w, [(y - om) ** 2 for y in o])
    s_t = _wsum(w, [(x - pm) ** 2 for x in p])
    r_squared = None if vp == 0 or vo == 0 else cov ** 2 / (vp * vo)
    k = None if stt == 0 else sxy / stt
    k_prime = None if syy == 0 else sxy / syy
    r0 = None if k is None or s_y == 0 else 1 - _wsum(w, [(y - k * x) ** 2 for x, y in zip(p, o)]) / s_y
    r0_prime = (None if k_prime is None or s_t == 0
                else 1 - _wsum(w, [(x - k_prime * y) ** 2 for x, y in zip(p, o)]) / s_t)
    return r_squared, k, k_prime, r0, r0_prime


def fom(p, o, w):
    overlap = [min(x, y) for x, y in zip(p, o)]
    misses = [max(y - m, F(0)) for y, m in zip(o, overlap)]
    false_alarms = [max(x - m, F(0)) for x, m in zip(p, overlap)]
    total = _wsum(w, overlap) + _wsum(w, misses) + _wsum(w, false_alarms)
    return None if total == 0 else 100 * _wsum(w, overlap) / total


KINDS_ALL = ("positive", "nonneg", "signed")
KINDS_POSITIVE = ("positive",)
KINDS_NONNEG = ("positive", "nonneg")

REFERENCES = {
    "MB": (mb, KINDS_ALL),
    "MAE": (mae, KINDS_ALL),
    "MAGE": (mae, KINDS_ALL),
    "CRPS": (mae, KINDS_ALL),
    "MSE": (mse, KINDS_ALL),
    "RMSE": (mse, KINDS_ALL),            # compared as the square
    "CRMSE": (crmse_squared, KINDS_ALL),  # compared as the square
    "STD": (std_squared, KINDS_ALL),      # compared as the square
    "RMSD": (rmsd_squared, KINDS_POSITIVE),  # compared as the square
    "MAD": (mad, KINDS_POSITIVE),
    "NMAEp": (nmaep_1, KINDS_POSITIVE),   # with p = 1
    "PinballLoss": (pinball, KINDS_ALL),
    "MBD": (mbd, KINDS_POSITIVE),
    "CRM": (crm, KINDS_POSITIVE),
    "MBF": (mbf, KINDS_POSITIVE),
    "NMBF": (nmbf, KINDS_ALL),
    "SD": (sd_squared, KINDS_POSITIVE),   # compared as the square
    "FBCH": (fbch, KINDS_POSITIVE),
    "MNB": (mnb, KINDS_POSITIVE),
    "MPE": (mpe, KINDS_POSITIVE),
    "FB": (fb, KINDS_POSITIVE),
    "FAE": (fae, KINDS_POSITIVE),
    "MFB": (mfb, KINDS_NONNEG),
    "MFE": (mfe, KINDS_NONNEG),
    "MAPE": (mape, KINDS_POSITIVE),
    "RE": (re, KINDS_POSITIVE),
    "MNAE": (re, KINDS_POSITIVE),
    "sMAPE": (smape, KINDS_NONNEG),
    "MSPE": (mspe, KINDS_POSITIVE),
    "RMSPE": (mspe, KINDS_POSITIVE),      # compared as the square
    "MRAE": (mrae, KINDS_POSITIVE),
    "NMSE": (nmse, KINDS_POSITIVE),
    "RAE": (rae, KINDS_ALL),
    "LCE": (lce, KINDS_ALL),
    "FAC2": (fac2, KINDS_NONNEG),
    "A10": (a10, KINDS_NONNEG),
    "A20": (a20, KINDS_NONNEG),
    "AIndex": (aindex, KINDS_NONNEG),
    "NSE": (nse, KINDS_ALL),
    "EC": (nse, KINDS_ALL),
    "SS": (nse, KINDS_ALL),
    "NNSE": (nnse, KINDS_ALL),
    "RelSE": (relse, KINDS_ALL),
    "RRSE": (relse, KINDS_ALL),           # compared as the square
    "R2": (r2, KINDS_ALL),
    "R": (r2, KINDS_ALL),                 # compared as the square
    "SBF": (sbf, KINDS_ALL),
    "EV": (ev, KINDS_ALL),
    "VAF": (vaf, KINDS_ALL),
    "LCCC": (lccc, KINDS_ALL),
    "lambda": (lambda_, KINDS_ALL),
    "WIA": (wia, KINDS_ALL),
    "WIAr": (wiar, KINDS_ALL),
    "RD": (rd, KINDS_POSITIVE),
    "CI": (ci_squared, KINDS_ALL),        # compared as the square
    "GTcriteria": (gt_criteria, KINDS_ALL),  # a tuple: every component is compared
    "FoM": (fom, KINDS_NONNEG),
}

# Metrics whose library value is squared before it is compared with the reference.
SQUARED = frozenset({"RMSE", "CRMSE", "STD", "RMSD", "RMSPE", "RRSE", "R", "SD", "CI"})

# Tuple metrics whose references return one Fraction (or None) per component.
TUPLES = frozenset({"GTcriteria"})

# Keyword arguments of the library call and of the reference, per metric.
ARGUMENTS = {
    "NMAEp": {"p": 1.0},
    "PinballLoss": {"alpha": 0.9},
}
REFERENCE_ARGUMENTS = {"PinballLoss": {"alpha": 0.9}}

# Data (pred, obs, weights) on a grid of quarters. The weights are integers or halves with a largest value
# and a sum that are powers of two, so that dividing by them is exact in floating point.
DATASETS = {
    "positive": [
        ([3, 3, 4, 6, 5, 9, 7, 8], [2, 3, 5, 4, 6, 8, 7, 9], [4, 2, 2, 1, 1, 2, 1, 3]),
        ([1.25, 1.5, 1.75, 3, 2.5, 4, 4.25, 4, 5.5, 5, 6.5, 1],
         [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 0.75], [4, 4, 4, 4, 3, 3, 2, 2, 2, 2, 1, 1]),
        ([4, 3, 2, 5, 6, 2, 3, 4], [3, 3, 3, 5, 5, 2, 2, 4], [0, 2, 2, 1, 1, 0.5, 0.5, 1]),
    ],
    "nonneg": [
        ([0, 2, 1, 1, 4, 0, 3, 6], [0, 0, 1, 2, 3, 0, 4, 5], [4, 2, 2, 1, 1, 2, 1, 3]),
        ([1, 1, 3, 2, 0, 4, 6, 0], [0, 1, 2, 3, 0, 5, 6, 0], [4, 2, 2, 2, 2, 2, 1, 1]),
    ],
    "signed": [
        ([-2, -2, 0, 1, 1, 3, 2, 5, -5, 1, 1, 0], [-3, -2, -1, 0, 1, 2, 3, 4, -4, 0.5, 1.5, -0.5],
         [4, 4, 4, 4, 3, 3, 2, 2, 2, 2, 1, 1]),
        ([2, -1, 3, 0, -2, 4, 1, -3], [1, -2, 3, 1, -1, 2, 2, -3], [4, 2, 2, 1, 1, 2, 1, 3]),
    ],
}


def fractions(values):
    return [F(v) for v in values]


def integer_weights(w):
    """The weights multiplied by the smallest number that makes them integers (a scale the metrics ignore)."""
    w = fractions(w)
    scale = lcm(*(x.denominator for x in w))
    return [int(x * scale) for x in w]


def duplicated(pred, obs, w):
    """The pairs repeated as often as their weight says, with weight 1 each, as Fractions."""
    counts = integer_weights(w)
    p, o = [], []
    for x, y, c in zip(fractions(pred), fractions(obs), counts):
        p.extend([x] * c)
        o.extend([y] * c)
    return p, o, [F(1)] * len(p)


def evaluate(abbr, pred, obs, w):
    """The exact reference value (a Fraction), or None where the metric is undefined for the data."""
    function, _ = REFERENCES[abbr]
    w = fractions(w)
    keep = [x > 0 for x in w]  # a pair of weight 0 is not part of the data
    pick = lambda values: [v for v, k in zip(fractions(values), keep) if k]  # noqa: E731
    return function(pick(pred), pick(obs), [x for x in w if x > 0], **REFERENCE_ARGUMENTS.get(abbr, {}))
