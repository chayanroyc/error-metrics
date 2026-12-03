"""Synthetic map pairs for the spatial_behaviour experiment.

Written from two sources, not copied:
- Gomez, Barboza, Hidalgo and Alfaro (2024), Int. J. Climatol. 44(13):4907-4924,
  https://doi.org/10.1002/joc.8619: Matern (nu = 1.5) random fields on a 5 x 5 grid, 100 states,
  with set correlation (rho), standard-deviation ratio (lambda) and mean gap (delta); the "disturbed"
  case applies a log-normal transformation to the reference field.
- Karpasitis, Hadjinicolaou and Zittis (2026), Geosci. Model Dev. 19:345-367,
  https://doi.org/10.5194/gmd-19-345-2026, with the authors' code Metric_evaluation.py
  (Zenodo 10.5281/zenodo.15094921, CC BY 4.0): one 10 x 10 Matern field, white-noise partner map,
  normal and skewed variants.

Interpretations are marked "reading" below. Nothing here is imported by the package.
"""

from functools import lru_cache

import numpy as np
from scipy.special import gamma, kv

NU = 1.5


def matern(r, form="standard", nu=NU):
    """Matern correlation at distance r (unit length scale, unit variance).

    "standard": nu = 1.5 closed form (1 + sqrt(3) r) exp(-sqrt(3) r); Gomez et al. used R RandomFields.
    "karpasitis_code": as coded in Metric_evaluation.py of Karpasitis et al.: s = sqrt(2 nu r)
    (the square root of 2 nu r, not sqrt(2 nu) r), C = 2^(1-nu) / Gamma(nu) s^nu K_nu(s), C = 1 at r = 0.
    """
    r = np.asarray(r, dtype=float)
    if form == "standard":
        a = np.sqrt(3.0) * r
        return (1.0 + a) * np.exp(-a)
    if form == "karpasitis_code":
        out = np.ones_like(r)
        pos = r > 0
        s = np.sqrt(2.0 * nu * r[pos])
        out[pos] = 2.0 ** (1.0 - nu) / gamma(nu) * s**nu * kv(nu, s)
        return out
    raise ValueError(form)


def grid_distances(g):
    """Euclidean distances between the integer indices of a g x g grid (unit spacing), flattened."""
    i, j = np.divmod(np.arange(g * g), g)
    return np.hypot(i[:, None] - i[None, :], j[:, None] - j[None, :])


def corr_matrix(g, form="standard"):
    return matern(grid_distances(g), form)


@lru_cache(maxsize=None)
def _factor(g, form):
    """Matrix A with A A^T = C (Cholesky; eigen-decomposition with negative eigenvalues set to 0 if needed)."""
    c = corr_matrix(g, form)
    try:
        return np.linalg.cholesky(c)
    except np.linalg.LinAlgError:
        w, v = np.linalg.eigh(c)
        return v * np.sqrt(np.clip(w, 0.0, None))


def gomez_pair(rng, rho, lam, delta, disturbed):
    """Return (x, y) = (reference, model): 2500 values, correlation rho, std ratio lam, mean gap delta.

    x' and y' are independent standard Matern fields (5 x 5 grid, 100 states). Disturbed: x' -> exp(1 + 0.5 x'),
    reading of "log-normal transformation (mu = 1, sigma = 0.5) applied to x'"; y' is untouched.
    y is built from the part of y' orthogonal to x', so the correlation, std ratio (population std) and
    mean gap are met exactly.
    """
    a = _factor(5, "standard")
    xp = (a @ rng.standard_normal((25, 100))).ravel()
    yp = (a @ rng.standard_normal((25, 100))).ravel()
    if disturbed:
        xp = np.exp(1.0 + 0.5 * xp)
    u, v = xp - xp.mean(), yp - yp.mean()
    vp = v - (v @ u) / (u @ u) * u
    w = rho * u / np.linalg.norm(u) + np.sqrt(1.0 - rho**2) * vp / np.linalg.norm(vp)
    x = u / u.std() + 10.0
    y = lam * w / w.std() + 10.0 + delta
    return x, y


def karpasitis_pair(rng, rho, lam, delta, skewed):
    """Return (x, y) = (reference, model): 100 values on one 10 x 10 realization.

    x ~ MVN(10, C / sigma_M^2) with C from "karpasitis_code", sigma_M = sqrt(trace(C) / d).
    Normal: y = lam (rho (x - xbar) + sqrt(1 - rho^2) A std(x)) + xbar + delta, A white noise N(0, 1).
    Skewed follows the authors' code, which differs from their Eq. 15 (bias added after exponentiation,
    no mean added back): x_d = exp(x - xbar); L = log x_d; y_d = exp(lam (rho (L - mean L)
    + sqrt(1 - rho^2) v std(L))) + delta, v ~ N(0, 1); y_d = max(y_d, 0).
    """
    g = 10
    c = corr_matrix(g, "karpasitis_code")
    sigma_m = np.sqrt(np.trace(c) / c.shape[0])
    x = 10.0 + _factor(g, "karpasitis_code") @ rng.standard_normal(g * g) / sigma_m
    xbar = x.mean()
    if not skewed:
        a = rng.standard_normal(g * g)
        y = lam * (rho * (x - xbar) + np.sqrt(1.0 - rho**2) * a * x.std()) + xbar + delta
        return x, y
    xd = np.exp(x - xbar)
    lg = np.log(xd)
    v = rng.standard_normal(g * g)
    yd = np.exp(lam * (rho * (lg - lg.mean()) + np.sqrt(1.0 - rho**2) * v * lg.std())) + delta
    return xd, np.maximum(yd, 0.0)
