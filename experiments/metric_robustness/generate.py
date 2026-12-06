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

A cell is arrangement x marginal x size. The observed raw values are c + s * marginal value with a
seeded random affine map per (cell, seed). Every damage changes one property of the RAW values exactly
(mean, SD, shape, pairing, order, a few large errors, net error). Predictions may leave the natural
support of the observed marginal; outside_share records how often. Levels of one (cell, seed) share
their random draws (common random numbers) except noise, which is drawn fresh for every level.
"""
from functools import lru_cache

import numpy as np
from scipy import stats

ARRANGEMENTS = ("unordered", "series", "profile", "map")
ORDERED = ("series", "profile", "map")
SIZES = {"unordered": (10, 30, 300, 1000), "series": (50, 365), "profile": (20, 60), "map": (10, 32)}
MARGINALS = ("normal", "skewed", "heavy", "zeros", "bounded")

ZERO_FRACTION = 0.4
LEVELS = {
    "offset": {"neg": [-0.25, -0.5, -1.0, -2.0], "pos": [0.25, 0.5, 1.0, 2.0]},
    "amplitude": {"neg": [0.8, 0.6, 0.4, 0.2], "pos": [1.25, 1.5, 2.0, 3.0]},
    "shape": {"neg": [-0.25, -0.5, -1.0, -1.5], "pos": [0.25, 0.5, 1.0, 1.5]},
    "noise": {"both": [0.2, 0.4, 0.6, 0.8, 0.9]},
    "shift": {"both": [1, 2, 3, 5]},
    "local": {"neg": [-1.0, -2.0, -4.0, -8.0], "pos": [1.0, 2.0, 4.0, 8.0]},
    "unbalanced": {"neg": [-0.25, -0.5, -1.0, -2.0], "pos": [0.25, 0.5, 1.0, 2.0]},
    "mixed": {"both": [0.25, 0.5, 1.0, 2.0]},
    "proportional": {"neg": [0.92, 0.78, 0.4], "pos": [1.12, 1.3, 1.6]},
    "units": {"both": [0.1, 10.0]},
    "scaling": {"both": [1.5, 2.0, 3.0]},
}
UNITS_BASE_GAIN = LEVELS["proportional"]["pos"][1]
SCALING_BASE_NOISE = 0.6
K_MAX = 5                 # largest shift; every shift level and the reference use the overlap obs[K_MAX:]
LOCAL_FRACTION = 0.1      # share of points hit by the local damage (at least 1 point)
UNBALANCED_FRACTION = 0.6  # share of points that get the + sign in the unbalanced damage
SHAPE_CAP = 3.0           # g_eff = g * min(1, SHAPE_CAP / max|z|)
CENTRED = ("normal", "heavy")  # marginals whose centre is moved by the affine map
EVAL_SEED_START = 1000    # evaluation seeds 1000 to 1499
CALIBRATION_SEEDS = range(100, 110)
V2_SEEDS = range(0, 40)   # used by the v2 experiment; never reused
AR_PHI, AR_SD = 0.7, 0.5
PROFILE_SLOPE, PROFILE_SD = 1.5, 0.5

_GAMMA = stats.gamma(a=2)
_T3 = stats.t(df=3)
_BETA = stats.beta(2, 5)


def cells():
    """All (arrangement, size, marginal) cells, 50 in total."""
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
# Affine map and observed raw values
# ---------------------------------------------------------------------------
def _ids(cell, seed):
    arr, size, marg = cell
    return [seed, ARRANGEMENTS.index(arr), size, MARGINALS.index(marg)]


def affine(cell, seed):
    """(s, c): raw = c + s * marginal value. s = 10^U(-2, 2); c = s U(-3, 3) for normal and heavy, else 0."""
    rng = np.random.default_rng(_ids(cell, seed) + [3])
    s = 10.0 ** rng.uniform(-2.0, 2.0)
    u = rng.uniform(-3.0, 3.0)
    return s, (s * u if cell[2] in CENTRED else 0.0)


def draws(cell, seed):
    """Random inputs of a (cell, seed): latent z, tie-break permutation, and fresh noise for every noise level."""
    ids = _ids(cell, seed)
    z = latent(cell[0], cell[1], np.random.default_rng(ids + [1]))
    perm = np.random.default_rng(ids + [2]).permutation(z.size)
    e = {s: np.random.default_rng(ids + [10 + i]).standard_normal(z.shape)
         for i, s in enumerate(LEVELS["noise"]["both"])}
    return {"z": z, "e": e, "perm": perm}


def observed(cell, seed, z):
    """Observed raw values: affine map of the marginal value of the latent field."""
    s, c = affine(cell, seed)
    if cell[2] == "zeros":
        pos, zp = zero_pattern(z)
        base = zeros_values(pos, zp)
    else:
        base = to_marginal(z, cell[2])
    return _check_finite(c + s * base, "observed")


def point_sets(cell, seed):
    """Fixed random point sets (bool arrays of the data shape): local, unbalanced A, mixed plus and minus."""
    n = int(np.prod(shape_of(cell[0], cell[1])))
    rng = np.random.default_rng(_ids(cell, seed) + [4])
    p1, p2, p3 = rng.permutation(n), rng.permutation(n), rng.permutation(n)
    shp = shape_of(cell[0], cell[1])

    def mask(idx):
        m = np.zeros(n, dtype=bool)
        m[idx] = True
        return m.reshape(shp)

    h = n // 2
    return {"local": mask(p1[:max(1, int(round(LOCAL_FRACTION * n)))]),
            "unb": mask(p2[:int(round(UNBALANCED_FRACTION * n))]),
            "plus": mask(p3[:h]), "minus": mask(p3[h:2 * h])}


# ---------------------------------------------------------------------------
# Damages, all in raw space (x observed, m = mean, sd = population SD)
# ---------------------------------------------------------------------------
def skew_change(z, g):
    """Rank-preserving skew change of a standardised z, re-standardised (metric_selection/generate.py 75-81)."""
    if z.std() == 0:
        return z.copy()
    y = (np.exp(g * z) - 1.0) / g
    return (y - y.mean()) / y.std()


def shape_geff(x, g):
    """Skew parameter after the per-pair cap: g * min(1, SHAPE_CAP / max|z|)."""
    sd = x.std()
    zmax = np.abs((x - x.mean()) / sd).max() if sd > 0 else 0.0
    return g * min(1.0, SHAPE_CAP / zmax) if zmax > 0 else g


def damage_offset(x, b):
    return x + b * x.std()


def damage_amplitude(x, a):
    m = x.mean()
    return m + a * (x - m)


def damage_shape(x, g):
    """Rank-preserving skew change with mean and SD of x kept."""
    m, sd = x.mean(), x.std()
    if sd == 0:
        return x.copy()
    return m + sd * skew_change((x - m) / sd, shape_geff(x, g))


def damage_local(x, mask, level):
    """Points in mask get + level * sd (signed level)."""
    return x + level * x.std() * mask


def damage_unbalanced(x, mask, level):
    """Mask points (60 %) get + level * sd, the others - level * sd. Net mean change = (2 * share - 1) * level * sd."""
    return x + level * x.std() * np.where(mask, 1.0, -1.0)


def damage_mixed(x, plus, minus, level):
    """Half of the points + level * sd, the other half - level * sd (centre point of odd n kept). Mean kept."""
    return x + level * x.std() * (plus.astype(float) - minus.astype(float))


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
    """(obs_cut, pred_cut) on the common overlap of the largest lag: obs[K_MAX:], pred[i] = obs[i - k]."""
    return obs[K_MAX:], obs[K_MAX - k:obs.shape[0] - k]


def scale_errors(obs, pred, c):
    """Raw-space error scaling: obs + c (pred - obs)."""
    return obs + c * (pred - obs)


def outside_share(cell, seed, pred):
    """Share of prediction values outside the natural support of the observed marginal."""
    pred = pred[np.isfinite(pred)]
    s, _ = affine(cell, seed)
    if cell[2] == "skewed":
        bad = pred <= 0
    elif cell[2] == "zeros":
        bad = pred < 0
    elif cell[2] == "bounded":
        bad = (pred < 0) | (pred > s * (1 + 1e-12))
    else:
        return 0.0
    return float(np.mean(bad))


# ---------------------------------------------------------------------------
# One (cell, seed)
# ---------------------------------------------------------------------------
OUTLIER_SHARES = (0.01, 0.05, 0.20)
STRESS_LEVELS = {"small": (2, 5), "plateau": (0.5,), "constant": (1,),
                 "missing": (0.1,), "mean_sd": (-1e-8, 0., 1e-8, 1.)}


def robustness_pairs(obs, rng):
    """Controls on the same slightly imperfect pair. Levels share locations and spike sizes."""
    sd = obs.std()
    residual = 0.05 * sd * rng.standard_normal(obs.shape)
    good = obs + residual
    yield "good", 0, obs, good
    order = rng.permutation(obs.size)
    spikes = rng.uniform(5, 10, obs.size) * sd
    spikes[::2] *= -1
    for i, share in enumerate(OUTLIER_SHARES):
        count = max(i + 2, int(np.ceil(share * obs.size)))
        if count > obs.size:
            raise ValueError("three distinct mixed-sign levels require at least four pairs")
        delta = np.zeros_like(obs)
        delta.flat[order[:count]] = spikes[:count]
        yield "outlier_obs", share, obs + delta, good
        yield "outlier_pred", share, obs, good + delta
    for n in STRESS_LEVELS["small"]:
        # Consecutive observations retain local dependence.
        start = rng.integers(obs.size - n + 1)
        yield "small", n, obs.ravel()[start:start+n], good.ravel()[start:start+n]
    for key, fraction in (("plateau", 0.5), ("constant", 1)):
        base = obs.copy()
        base.flat[:int(base.size * fraction)] = obs.flat[0]
        yield key, fraction, base, base + residual
    o, p = obs.copy(), good.copy()
    count = max(2, int(np.ceil(0.1 * obs.size)))
    o.flat[order[:count:2]] = np.nan
    p.flat[order[1:count:2]] = np.nan
    yield "missing", 0.1, o, p
    for centre in STRESS_LEVELS["mean_sd"]:
        base = obs - obs.mean() + centre * sd
        yield "mean_sd", centre, base, base + residual


def make_pairs(cell, seed):
    """List of (damage, level, obs, pred) for one (cell, seed).

    "undamaged" is obs against itself; "shift_ref" (level 0) is the undamaged pair on the common overlap
    of the shift pairs; "scaling" uses the noise 0.6 pair as its base.
    """
    arr = cell[0]
    d = draws(cell, seed)
    z = d["z"]
    obs = observed(cell, seed, z)
    sets = point_sets(cell, seed)
    out = [("undamaged", 0.0, obs, obs.copy())]
    for lv in LEVELS["offset"]["neg"] + LEVELS["offset"]["pos"]:
        out.append(("offset", lv, obs, damage_offset(obs, lv)))
    for lv in LEVELS["amplitude"]["neg"] + LEVELS["amplitude"]["pos"]:
        out.append(("amplitude", lv, obs, damage_amplitude(obs, lv)))
    for lv in LEVELS["shape"]["neg"] + LEVELS["shape"]["pos"]:
        out.append(("shape", lv, obs, damage_shape(obs, lv)))
    for s in LEVELS["noise"]["both"]:
        out.append(("noise", s, obs, reassign(obs, noise_latent(z, d["e"][s], s), d["perm"])))
    for lv in LEVELS["local"]["neg"] + LEVELS["local"]["pos"]:
        out.append(("local", lv, obs, damage_local(obs, sets["local"], lv)))
    for lv in LEVELS["unbalanced"]["neg"] + LEVELS["unbalanced"]["pos"]:
        out.append(("unbalanced", lv, obs, damage_unbalanced(obs, sets["unb"], lv)))
    for lv in LEVELS["mixed"]["both"]:
        out.append(("mixed", lv, obs, damage_mixed(obs, sets["plus"], sets["minus"], lv)))
    if arr in ORDERED:
        o = obs[K_MAX:]
        out.append(("shift_ref", 0.0, o, o.copy()))
        for k in LEVELS["shift"]["both"]:
            out.append(("shift", k, *shifted(obs, k)))
    base = dict(((k, lv), p) for k, lv, _, p in out)[("noise", SCALING_BASE_NOISE)]
    for c in LEVELS["scaling"]["both"]:
        out.append(("scaling", c, obs, scale_errors(obs, base, c)))
    for levels in LEVELS["proportional"].values():
        for gain in levels:
            out.append(("proportional", gain, obs, gain * obs))
    for factor in LEVELS["units"]["both"]:
        out.append(("units", factor, factor * obs, factor * (UNITS_BASE_GAIN * obs)))
    out.extend(robustness_pairs(obs, np.random.default_rng(_ids(cell, seed) + [5])))
    return out
