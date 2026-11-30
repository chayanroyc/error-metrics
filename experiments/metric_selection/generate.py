"""Base series and the six single-property error recipes (design v2).

Every recipe changes ONE property of the observed series and holds the others
fixed. Type A (zero-mean anomaly) works on the raw values. Type P (positive,
skewed) works on the log values, so predictions stay positive.
"""
import numpy as np

ERRORS = ("offset", "amplitude", "timing", "noise", "outliers", "shape")
DTYPES = ("P", "A")
LENGTHS = (50, 365, 3650)

# Levels per error type. Each side lists its non-zero levels; level 0 is shared.
# offset: b in sd units (signed). amplitude: factor a. timing: shift k in steps.
# noise: s. outliers: fraction f. shape: g (signed skew parameter).
LEVELS = {
    "offset": {"neg": [-0.25, -0.5, -1.0, -2.0], "pos": [0.25, 0.5, 1.0, 2.0]},
    "amplitude": {"neg": [0.8, 0.6, 0.4, 0.2], "pos": [1.25, 1.5, 2.0, 3.0]},
    "timing": {"both": [1, 2, 3, 5, 7, 10]},
    "noise": {"both": [0.2, 0.4, 0.6, 0.8, 0.9]},
    "outliers": {"both": [0.01, 0.02, 0.05, 0.1]},
    "shape": {"neg": [-0.25, -0.5, -1.0, -1.5], "pos": [0.25, 0.5, 1.0, 1.5]},
}
NEUTRAL = {"offset": 0.0, "amplitude": 1.0, "timing": 0, "noise": 0.0,
           "outliers": 0.0, "shape": 0.0}
# Order in which several errors are stacked in a mixture.
ORDER = ("shape", "amplitude", "noise", "timing", "outliers", "offset")
SPIKE_SD = 5.0


def level_magnitude(error, level):
    """Distance of a level from the neutral value (used for rank correlation)."""
    return abs(level - NEUTRAL[error])


def base_series(dtype, n, seed):
    """Observed series: seasonal cycle plus AR(1), seeded."""
    rng = np.random.default_rng([seed, n, 0 if dtype == "P" else 1, 1])
    period = 365 if n >= 365 else 25
    t = np.arange(n)
    phase = rng.uniform(0, 2 * np.pi)
    phi, target_sd = 0.7, 0.5
    innov = target_sd * np.sqrt(1 - phi ** 2)
    e = rng.normal(0, innov, n)
    ar = np.zeros(n)
    ar[0] = rng.normal(0, target_sd)
    for i in range(1, n):
        ar[i] = phi * ar[i - 1] + e[i]
    w = 0.5 * np.sin(2 * np.pi * t / period + phase) + ar
    if dtype == "P":
        return np.exp(w + 1.0)
    return w - w.mean()


def _to_w(obs, dtype):
    return np.log(obs) if dtype == "P" else obs.copy()


def _from_w(w, dtype):
    return np.exp(w) if dtype == "P" else w


def apply_errors(obs, dtype, rng, **levels):
    """Return the prediction series with the named error levels applied.

    Unnamed errors stay neutral. Errors stack in the order given by ORDER.
    """
    unknown = set(levels) - set(ERRORS)
    if unknown:
        raise ValueError(f"unknown error types {unknown}")
    lv = {**NEUTRAL, **levels}
    w = _to_w(obs, dtype)
    for err in ORDER:
        x = lv[err]
        if err == "shape" and x != 0:
            m, sd = w.mean(), w.std()
            if sd > 0:
                z = (w - m) / sd
                y = (np.exp(x * z) - 1.0) / x
                y = (y - y.mean()) / y.std()
                w = m + sd * y
        elif err == "amplitude" and x != 1.0:
            m = w.mean()
            w = m + x * (w - m)
        elif err == "noise" and x != 0:
            m, sd = w.mean(), w.std()
            w = m + np.sqrt(1 - x ** 2) * (w - m) + x * sd * rng.normal(size=w.size)
        elif err == "timing" and x != 0:
            w = np.roll(w, int(x))
        elif err == "outliers" and x != 0:
            n = w.size
            k = max(1, int(round(x * n)))
            idx = rng.choice(n, size=k, replace=False)
            signs = np.where(np.arange(k) % 2 == 0, 1.0, -1.0)
            rng.shuffle(signs)
            sd = w.std()
            before_raw = _from_w(w, dtype)
            w = w.copy()
            w[idx] += signs * SPIKE_SD * sd
            raw = _from_w(w, dtype)
            if dtype == "P":
                raw = raw * (before_raw.mean() / raw.mean())
            else:
                raw = raw - (raw.mean() - before_raw.mean())
            w = _to_w(raw, dtype)
        elif err == "offset" and x != 0:
            w = w + x * w.std()
    return _from_w(w, dtype)


def single_error_series(dtype, n, seed, error, level):
    """Observed and predicted series for one error type at one level."""
    obs = base_series(dtype, n, seed)
    rng = np.random.default_rng([seed, n, 0 if dtype == "P" else 1, 2,
                                 ERRORS.index(error), int(round(abs(level) * 1000))])
    return obs, apply_errors(obs, dtype, rng, **{error: level})


def conditions():
    """List of (error, side, level) for the single-property grid; level 0 once per error."""
    out = []
    for err in ERRORS:
        out.append((err, "zero", NEUTRAL[err]))
        for side, lvls in LEVELS[err].items():
            out.extend((err, side, lv) for lv in lvls)
    return out


# Mixture and Cinkus-test settings.
MIX_RANGES = {"offset": (-2.0, 2.0), "k": (0, 10), "noise": (0.0, 0.9),
              "outliers": (0.0, 0.1), "shape": (-1.5, 1.5), "loga": (np.log(0.3), np.log(3.0))}
HIGH = {"offset": 1.0, "amplitude": 0.5, "timing": 10, "noise": 0.6,
        "outliers": 0.05, "shape": 1.0}


def mixture_levels(rng):
    r = MIX_RANGES
    return {
        "offset": rng.uniform(*r["offset"]),
        "amplitude": float(np.exp(rng.uniform(*r["loga"]))),
        "timing": int(rng.integers(r["k"][0], r["k"][1] + 1)),
        "noise": rng.uniform(*r["noise"]),
        "outliers": rng.uniform(*r["outliers"]),
        "shape": rng.uniform(*r["shape"]),
    }


def high_levels(rng):
    """High level of each error with a random side where the error has two sides."""
    h = dict(HIGH)
    for e in ("offset", "shape"):
        h[e] = h[e] * rng.choice([-1.0, 1.0])
    if rng.random() < 0.5:
        h["amplitude"] = 1.0 / h["amplitude"]
    return h
