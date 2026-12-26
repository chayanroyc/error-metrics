"""Synthetic series and error recipes for the error_sources validation.

Observations are the truth: hourly values with a diurnal cycle, synoptic
(multi-day) variation and AR(1) noise. Each case builds the predictions by
injecting one error source, two sources, or a trap, into the observations.
Sizes are in units of the standard deviation of the observations (sdO).
"""

import numpy as np

N_HOURLY = 24 * 60  # 60 days
MAX_LAG = 8
N_SEEDS = 20
COMPONENTS = ("timing", "bias", "amplitude", "nonlinearity", "scatter")


def diurnal_phase_of(seed: int) -> float:
    """The diurnal phase (radians) that make_observations(seed) draws first."""
    return float(np.random.default_rng(seed).uniform(0, 2 * np.pi))


def make_observations(seed: int, n: int = N_HOURLY, diurnal_phase=None) -> np.ndarray:
    """Hourly series. ``diurnal_phase`` overrides the random diurnal phase (the draw is still made,
    so the synoptic and AR(1) components depend on ``seed`` only)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    phase = rng.uniform(0, 2 * np.pi)
    if diurnal_phase is not None:
        phase = diurnal_phase
    diurnal = 8.0 * np.sin(2 * np.pi * t / 24 + phase)
    synoptic = np.zeros(n)
    for period_days in rng.uniform(3, 7, size=3):
        synoptic += 3.0 * np.sin(2 * np.pi * t / (24 * period_days) + rng.uniform(0, 2 * np.pi))
    phi, sd = 0.8, 2.0
    noise = np.empty(n)
    noise[0] = rng.normal(0, sd)
    innov = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    for i in range(1, n):
        noise[i] = phi * noise[i - 1] + innov[i]
    return 20.0 + diurnal + synoptic + noise


def delay(x: np.ndarray, k: int) -> np.ndarray:
    """Series that is k steps late: out[i] = x[i - k]. The first k values repeat x[0] (outside the comparison window)."""
    out = np.empty_like(x)
    if k == 0:
        return x.copy()
    out[k:] = x[:-k]
    out[:k] = x[0]
    return out


def phase_offset_steps(seed: int) -> float:
    """Signed lag in steps (positive = model late) of the diurnal phase error in the case
    "trap_diurnal_phase_error": observations of ``seed`` against predictions built from a random other series."""
    pred_seed = int(np.random.default_rng(10_000 + seed).integers(1, 10 ** 9))
    d = (diurnal_phase_of(seed) - diurnal_phase_of(pred_seed)) * 24 / (2 * np.pi)
    return float((d + 12) % 24 - 12)


def saturate(o: np.ndarray, quantile: float) -> np.ndarray:
    """Clip at an observed quantile, then match the mean and SD of the observations (a model calibrated overall that saturates)."""
    clipped = np.minimum(o, np.quantile(o, quantile))
    return o.mean() + (clipped - clipped.mean()) * (o.std() / clipped.std())


def t_noise(rng, n, scale, df=2.5):
    return scale * rng.standard_t(df, n)


# Each case: kind, expected components, injected lag (or None), build(o, rng, sd) -> predictions, extras.
def _cases():
    cases = {}

    def add(name, kind, expect, build, lag=None, n=N_HOURLY, **extra):
        cases[name] = dict(kind=kind, expect=tuple(expect), build=build, lag=lag, n=n, **extra)

    for k in (1, 2, 4):
        add(f"lag_{k}", "single", ["timing"], lambda o, r, s, k=k: delay(o, k), lag=k)
    for size in (0.25, 0.5, 1.0):
        add(f"bias_{size}", "single", ["bias"], lambda o, r, s, z=size: o + z * s)
    for slope in (0.6, 0.8, 1.2):
        add(f"slope_{slope}", "single", ["amplitude"], lambda o, r, s, b=slope: o.mean() + b * (o - o.mean()))
    for q in (0.6, 0.45, 0.3):
        add(f"saturation_q{q}", "single", ["nonlinearity"], lambda o, r, s, q=q: saturate(o, q))
    # Plain ceiling: no rescaling, so the curve also shifts the mean and flattens the line.
    for q in (0.9, 0.75, 0.6):
        add(f"ceiling_q{q}", "ceiling", ["bias", "amplitude", "nonlinearity"],
            lambda o, r, s, q=q: np.minimum(o, np.quantile(o, q)), curve_note=True)
        add(f"ceiling_q{q}_noise", "ceiling", ["bias", "amplitude", "nonlinearity", "scatter"],
            lambda o, r, s, q=q: np.minimum(o, np.quantile(o, q)) + r.normal(0, 0.25 * s, o.size), curve_note=True)
    # No curve: the note must stay away.
    add("smooth_noise", "ceiling", ["amplitude", "scatter"],
        lambda o, r, s: o.mean() + 0.6 * (o - o.mean()) + r.normal(0, 0.25 * s, o.size), curve_note=False)
    add("bias_noise", "ceiling", ["bias", "scatter"], lambda o, r, s: o + 0.5 * s + r.normal(0, 0.25 * s, o.size), curve_note=False)
    for scale in (0.25, 0.5, 1.0):
        add(f"spikes_{scale}", "single", ["scatter"], lambda o, r, s, c=scale: o + t_noise(r, o.size, c * s), outlier="heavy")
    for size in (0.25, 0.5, 1.0):
        add(f"noise_{size}", "single", ["scatter"], lambda o, r, s, z=size: o + r.normal(0, z * s, o.size), outlier="normal")
    # pairs
    add("pair_lag2_bias", "pair", ["timing", "bias"], lambda o, r, s: delay(o, 2) + 0.5 * s, lag=2)
    add("pair_slope_saturation", "pair", ["amplitude", "nonlinearity"],
        lambda o, r, s: o.mean() + 0.8 * (saturate(o, 0.45) - o.mean()))
    add("pair_spikes_noise", "pair", ["scatter"], lambda o, r, s: o + r.normal(0, 0.3 * s, o.size) + t_noise(r, o.size, 0.3 * s),
        outlier="heavy_mixed")
    # traps
    def ar1_noise(r, n, sd, phi=0.7):
        e = np.empty(n)
        e[0] = r.normal(0, sd)
        inn = r.normal(0, sd * np.sqrt(1 - phi ** 2), n)
        for i in range(1, n):
            e[i] = phi * e[i - 1] + inn[i]
        return e

    # Short series with autocorrelated noise and no curve: how often the note appears by chance.
    for n in (70, 120):  # the timing step leaves 62 and 104 points
        add(f"smooth_ar1_noise_n{n}", "ceiling", ["amplitude", "scatter"],
            lambda o, r, s: o.mean() + 0.6 * (o - o.mean()) + ar1_noise(r, o.size, 0.5 * s), n=n, seeds=400,
            curve_note=False, report_only=True)
    add("trap_pure_noise", "trap", ["scatter"], lambda o, r, s: o + ar1_noise(r, o.size, 0.5 * s), trap="pure_noise")
    add("trap_noise_grows_with_level", "trap", ["scatter"],
        lambda o, r, s: o + r.normal(0, 1, o.size) * 0.8 * s * (o - o.min()) / (o.max() - o.min()), trap="growing_noise")

    def trend_lag(o, r, s):
        return delay(o, 2)

    add("trap_trend_lag", "trap", ["timing"], trend_lag, lag=2, trap="trend_lag", trend=0.02)

    def lag_flip(o, r, s):
        p = np.empty_like(o)
        h = o.size // 2
        p[:h] = delay(o, 2)[:h]
        p[h:] = np.concatenate((o[2:], [o[-1], o[-1]]))[h:]  # model early by 2 in the second half
        return p

    add("trap_lag_changes_sign", "trap", ["timing"], lag_flip, trap="lag_flip")
    # unrelated predictions
    # Unrelated smooth predictions: same diurnal cycle as the observations (same phase and amplitude);
    # synoptic and AR(1) components are independent draws.
    add("trap_unrelated_smooth", "trap", [], lambda o, r, s, seed: make_observations(
        int(r.integers(1, 10**9)), o.size, diurnal_phase=diurnal_phase_of(seed)), trap="unrelated", needs_seed=True)
    # Same cycle in a random phase: a diurnal phase error of up to 12 h.
    add("trap_diurnal_phase_error", "trap", [], lambda o, r, s: make_observations(int(r.integers(1, 10**9)), o.size),
        trap="phase_error")
    add("trap_unrelated_white", "trap", [], lambda o, r, s: r.normal(o.mean(), o.std(), o.size), trap="unrelated")
    # true 2-step lag plus white noise
    for z in (0.25, 0.5, 1.0):
        add(f"noisy_lag2_{z}", "trap", ["timing"], lambda o, r, s, z=z: delay(o, 2) + r.normal(0, z * s, o.size),
            lag=2, trap="noisy_lag", report_only=(z == 1.0))
    add("trap_short_n100", "trap", ["timing"], lambda o, r, s: delay(o, 2) + r.normal(0, 0.2 * s, o.size),
        lag=2, n=100, trap="short")
    return cases


CASES = _cases()
