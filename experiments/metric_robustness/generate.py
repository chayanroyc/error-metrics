"""Paired samples for the metric_robustness experiment: latent Gaussian z, then a marginal.

Sources (methods only, no code copied):
- Cario and Nelson (1997), Modeling and generating random vectors with arbitrary marginal
  distributions and correlation matrix, Technical report, Northwestern University: a latent
  Gaussian vector is mapped to any marginal by x = F^-1(Phi(z)).
- Gomez, Barboza, Hidalgo and Alfaro (2024), Int. J. Climatol. 44(13):4907-4924,
  https://doi.org/10.1002/joc.8619: Matern (nu = 1.5) random fields for the map arrangement.

Re-implemented here from the following lines of the tracked experiments (not imported, so their
tracked results cannot change):
- experiments/metric_selection/generate.py lines 36-52 (seasonal cycle + AR(1) series) and
  lines 75-81 (rank-preserving skew change).
- experiments/spatial_behaviour/generate.py lines 54-62 (Cholesky factor with eigen fallback).

A cell is arrangement x marginal x size. Damages act on the latent z (so ranks are kept) or
reassign the observed values (pairing damage) or move them in order (shift). Within one
(cell, seed) every damage level uses the same random draws (common random numbers).
"""
from functools import lru_cache

import numpy as np
from scipy import stats

ARRANGEMENTS = ("unordered", "series", "profile", "map")
ORDERED = ("series", "profile", "map")
SIZES = {"unordered": (30, 300), "series": (50, 365), "profile": (20, 60), "map": (10, 32)}
MARGINALS = ("normal", "skewed", "heavy", "zeros", "bounded")

ZERO_FRACTION = 0.4
LEVELS = {
    "offset": {"neg": [-0.25, -0.5, -1.0, -2.0], "pos": [0.25, 0.5, 1.0, 2.0]},
    "amplitude": {"neg": [0.8, 0.6, 0.4, 0.2], "pos": [1.25, 1.5, 2.0, 3.0]},
    "shape": {"neg": [-0.25, -0.5, -1.0, -1.5], "pos": [0.25, 0.5, 1.0, 1.5]},
    "noise": {"both": [0.2, 0.4, 0.6, 0.8, 0.9]},
    "shift": {"both": [1, 2, 3, 5]},
    "scaling": {"both": [1.5, 2.0, 3.0]},
}
NEUTRAL = {"offset": 0.0, "amplitude": 1.0, "shape": 0.0, "noise": 0.0, "scaling": 1.0}
SCALING_BASE_NOISE = 0.6
AR_PHI, AR_SD = 0.7, 0.5
PROFILE_SLOPE, PROFILE_SD = 1.5, 0.5

_GAMMA = stats.gamma(a=2)
_T3 = stats.t(df=3)
_BETA = stats.beta(2, 5)


def cells():
    """All (arrangement, size, marginal) cells, 40 in total."""
    return [(a, n, m) for a in ARRANGEMENTS for n in SIZES[a] for m in MARGINALS]


def cell_name(cell):
    return "{}-{}-{}".format(*cell)


def shape_of(arr, size):
    return (size, size) if arr == "map" else (size,)


# ---------------------------------------------------------------------------
# Latent fields
# ---------------------------------------------------------------------------
def matern(r):
    """Matern nu = 1.5 correlation, (1 + sqrt(3) r) exp(-sqrt(3) r), r in correlation lengths."""
    a = np.sqrt(3.0) * np.asarray(r, dtype=float)
    return (1.0 + a) * np.exp(-a)


def _factor_of(c):
    """A with A A^T = C: Cholesky, else eigen-decomposition with negative eigenvalues set to 0."""
    try:
        return np.linalg.cholesky(c)
    except np.linalg.LinAlgError:
        w, v = np.linalg.eigh(c)
        return v * np.sqrt(np.clip(w, 0.0, None))


@lru_cache(maxsize=None)
def _profile_factor(n):
    lev = np.arange(n)
    return _factor_of(matern(np.abs(lev[:, None] - lev[None, :]) / (n / 8.0)))


@lru_cache(maxsize=None)
def _map_factor(g):
    i, j = np.divmod(np.arange(g * g), g)
    d = np.hypot(i[:, None] - i[None, :], j[:, None] - j[None, :])
    return _factor_of(matern(d / (g / 5.0)))


def standardise(z):
    """Mean 0 and population SD 1."""
    z = np.asarray(z, dtype=float)
    return (z - z.mean()) / z.std()


def latent(arr, size, rng):
    """Standardised latent Gaussian field of the arrangement (shape_of(arr, size))."""
    if arr == "unordered":
        z = rng.standard_normal(size)
    elif arr == "series":
        period = 365 if size >= 365 else 25
        t = np.arange(size)
        phase = rng.uniform(0, 2 * np.pi)
        innov = AR_SD * np.sqrt(1 - AR_PHI ** 2)
        e = rng.normal(0, innov, size)
        ar = np.zeros(size)
        ar[0] = rng.normal(0, AR_SD)
        for i in range(1, size):
            ar[i] = AR_PHI * ar[i - 1] + e[i]
        z = 0.5 * np.sin(2 * np.pi * t / period + phase) + ar
    elif arr == "profile":
        trend = np.linspace(PROFILE_SLOPE, -PROFILE_SLOPE, size)
        z = trend + PROFILE_SD * (_profile_factor(size) @ rng.standard_normal(size))
    elif arr == "map":
        z = (_map_factor(size) @ rng.standard_normal(size * size)).reshape(size, size)
    else:
        raise ValueError(arr)
    return standardise(z)


# ---------------------------------------------------------------------------
# Marginals (Cario and Nelson 1997), tail-safe
# ---------------------------------------------------------------------------
def tail_safe(dist, z):
    """dist.ppf(Phi(z)) for z <= 0 and dist.isf(Phi(-z)) for z > 0 (keeps precision in both tails)."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    lo = z <= 0
    out[lo] = dist.ppf(stats.norm.cdf(z[lo]))
    out[~lo] = dist.isf(stats.norm.sf(z[~lo]))
    return out


def _check_finite(x, what):
    if not np.all(np.isfinite(x)):
        raise ValueError(f"generator bug: non-finite value in {what}")
    return x


def zero_pattern(z):
    """Observed latent z -> (positive mask, z+ of the positive points). Phi(z) < 0.4 is zero."""
    z = np.asarray(z, dtype=float)
    pos = stats.norm.cdf(z) > ZERO_FRACTION
    zp = np.full(z.shape, np.nan)
    up = pos & (z > 0)
    lo = pos & ~up
    zp[up] = stats.norm.isf(stats.norm.sf(z[up]) / (1 - ZERO_FRACTION))
    zp[lo] = stats.norm.ppf((stats.norm.cdf(z[lo]) - ZERO_FRACTION) / (1 - ZERO_FRACTION))
    return pos, zp


def to_marginal(z, marginal):
    """Raw values for a latent field z (non-zeros marginals)."""
    if marginal == "normal":
        raw = np.asarray(z, dtype=float).copy()
    elif marginal == "skewed":
        raw = np.exp(0.8 * np.asarray(z, dtype=float))
    elif marginal == "heavy":
        raw = tail_safe(_T3, z)
    elif marginal == "bounded":
        raw = tail_safe(_BETA, z)
    else:
        raise ValueError(marginal)
    return _check_finite(raw, marginal)


def zeros_values(pos, zp):
    """Zero-inflated values: 0 where not pos, gamma(a=2) of z+ where pos."""
    raw = np.zeros(pos.shape)
    raw[pos] = tail_safe(_GAMMA, zp[pos])
    return _check_finite(raw, "zeros")


# ---------------------------------------------------------------------------
# Damages
# ---------------------------------------------------------------------------
def skew_change(z, g):
    """Rank-preserving skew change (metric_selection/generate.py 75-81, applied to the latent)."""
    m, sd = z.mean(), z.std()
    if sd == 0:
        return z.copy()
    y = (np.exp(g * (z - m) / sd) - 1.0) / g
    y = (y - y.mean()) / y.std()
    return m + sd * y


def damage_latent(z, kind, level):
    """Marginal damage of a latent vector z (ranks kept)."""
    if kind == "offset":
        return z + level
    if kind == "amplitude":
        m = z.mean()
        return m + level * (z - m)
    if kind == "shape":
        return skew_change(z, level)
    raise ValueError(kind)


def noise_latent(z, e, s):
    """Pairing damage on the latent: z' = sqrt(1 - s^2) z + s e."""
    return np.sqrt(1.0 - s ** 2) * z + s * e


def reassign(obs, zprime, perm):
    """Prediction = the observed values, placed by the rank of z' (ties broken by perm)."""
    flat = zprime.ravel()
    order = np.lexsort((perm, flat))  # ascending z', ties by perm
    pred = np.empty(flat.size)
    pred[order] = np.sort(obs.ravel())
    return pred.reshape(obs.shape)


def shifted(obs, k):
    """(obs_cut, pred_cut): pred[i] = obs[i - k], both cut to the overlap (first k rows dropped)."""
    return obs[k:], obs[:-k]


def scale_errors(obs, pred, c):
    """Raw-space error scaling: obs + c (pred - obs)."""
    return obs + c * (pred - obs)


# ---------------------------------------------------------------------------
# One (cell, seed)
# ---------------------------------------------------------------------------
def draws(cell, seed):
    """The random inputs of a (cell, seed): latent z, noise e and tie-break permutation."""
    arr, size, marg = cell
    ids = [seed, ARRANGEMENTS.index(arr), size, MARGINALS.index(marg)]
    z = latent(arr, size, np.random.default_rng(ids + [1]))
    rng = np.random.default_rng(ids + [2])
    n = z.size
    return {"z": z, "e": rng.standard_normal(z.shape), "perm": rng.permutation(n)}


def observed(cell, z):
    """Observed raw values and, for zeros, the (mask, z+) pair."""
    if cell[2] == "zeros":
        pos, zp = zero_pattern(z)
        return zeros_values(pos, zp), (pos, zp)
    return to_marginal(z, cell[2]), None


def damaged_marginal(cell, z, zinfo, kind, level):
    """Prediction of a marginal damage; for zeros only the positive points move."""
    if cell[2] == "zeros":
        pos, zp = zinfo
        zq = zp.copy()
        zq[pos] = damage_latent(zp[pos], kind, level)
        return zeros_values(pos, zq)
    return to_marginal(damage_latent(z, kind, level), cell[2])


def make_pairs(cell, seed):
    """List of (damage, level, obs, pred) for one (cell, seed).

    damage "undamaged" is obs against itself; "shift_ref" is the undamaged pair on the overlap
    of the shift of the same level; "scaling" level 1 is the base pair (noise 0.6) and is not repeated.
    """
    arr, _, _ = cell
    d = draws(cell, seed)
    z = d["z"]
    obs, zinfo = observed(cell, z)
    out = [("undamaged", 0.0, obs, obs.copy())]
    for kind in ("offset", "amplitude", "shape"):
        for lv in LEVELS[kind]["neg"] + LEVELS[kind]["pos"]:
            out.append((kind, lv, obs, damaged_marginal(cell, z, zinfo, kind, lv)))
    for s in LEVELS["noise"]["both"]:
        out.append(("noise", s, obs, reassign(obs, noise_latent(z, d["e"], s), d["perm"])))
    if arr in ORDERED:
        for k in LEVELS["shift"]["both"]:
            o, p = shifted(obs, k)
            out.append(("shift_ref", k, o, o.copy()))
            out.append(("shift", k, o, p))
    base = reassign(obs, noise_latent(z, d["e"], SCALING_BASE_NOISE), d["perm"])
    for c in LEVELS["scaling"]["both"]:
        out.append(("scaling", c, obs, scale_errors(obs, base, c)))
    return out
