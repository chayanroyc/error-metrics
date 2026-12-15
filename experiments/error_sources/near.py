"""Validate the correlation check of error_sources(..., near=...) on synthetic data.

Each case builds a leftover error e of unit variance plus a planted pattern of unit variance in one or two
items of ``near`` (a place, a time, a temperature, an instrument, ...), or no pattern. The observations are drawn
independently of the items, and the predictions carry a bias, a slope of about 0.8 and a mild saturation, so the
call must find the pattern after the bias, amplitude and nonlinearity steps. Rows are shuffled.

Tags: T is a true cause (should be detected in at least 90% of runs). F is not a cause (false detection, at most
8%). ~ is an item that follows from the cause (printed, not judged).

A second part checks timing by real time on gappy site records (15 sites with 96 hourly values, true delay 0 or
2 steps, max_lag 4), with and without ``near``.

Run from this folder:  python near.py [runs per case, default 100] [runs per timing case, default 30]
Writes results/near_summary.json. The runs use several processes. With the default sizes it takes about 4 minutes.
"""

import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2]))
from error_metrics import error_sources  # noqa: E402

warnings.simplefilter("ignore")
LAGS_MAX = 4          # max_lag of the timing cases
GAPS = ("complete", "5% missing", "20% missing", "one long gap per site", "separate days")


# ---- generators -----------------------------------------------------------------------------------------------
def z(a):
    """Centre and scale to unit variance."""
    return (a - a.mean()) / a.std()


def ar(n, phi, rng, m=1):
    """m autoregressive series of length n with unit variance and coefficient phi (200 steps of burn-in)."""
    a = rng.normal(size=(n + 200, m))
    for i in range(1, n + 200):
        a[i] = phi * a[i - 1] + np.sqrt(1 - phi ** 2) * a[i]
    return a[200:]


def _shuffled(pattern, meta, rng, order_first=False):
    """Leftover error = pattern + unit noise; rows in random order. ``order_first`` draws the order before the noise."""
    n = len(meta[next(iter(meta))])
    if order_first:
        q = rng.permutation(n)
        e = pattern + rng.normal(size=n)
    else:
        e = pattern + rng.normal(size=n)
        q = rng.permutation(n)
    return e[q], {k: x[q] for k, x in meta.items()}


def basic(layout, cause, rng):
    """Stations (30 x 40), a series, a map and a flight track, each with one planted pattern."""
    if layout == "stations":
        S, T = 30, 40
        P = rng.uniform(0, 500, (S, 2))
        s, t = [a.ravel() for a in np.meshgrid(np.arange(S), np.arange(T), indexing="ij")]
        temp = 8 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 4, S)[s] + rng.normal(0, 2, S * T)
        if cause.endswith("*"):   # one instrument per station
            inst = np.array(list("ABC"))[rng.integers(0, 3, S)][s]
        else:
            inst = np.array(list("ABC"))[rng.integers(0, 3, S * T)]
        meta = {"place": P[s], "time": t.astype(float), "temperature": temp, "instrument": inst}
        pat = {"place": rng.normal(size=S)[s], "time": rng.normal(size=T)[t],
               "moving region": np.sin(P[s, 0] / 150 + t / 8), "site drift": ar(T, .9, rng, S)[t, s]}
    elif layout == "series":
        n = 1200
        t = np.arange(n)
        temp = ar(n, .95, rng)[:, 0]
        meta = {"time": t.astype(float), "temperature": temp, "instrument": np.array(list("ABC"))[rng.integers(0, 3, n)]}
        pat = {"time": ar(n, .95, rng)[:, 0]}
    elif layout == "map":
        n = 1200
        P = rng.uniform(0, 500, (n, 2))
        alt = 1000 * np.sin(P[:, 0] / 90) * np.cos(P[:, 1] / 70) + rng.normal(0, 200, n)
        temp = alt
        meta = {"place": P, "altitude": alt, "instrument": np.array(list("ABC"))[rng.integers(0, 3, n)]}
        pat = {"place": np.sin(P[:, 0] / 60 + 1) + np.sin(P[:, 1] / 50)}
    elif layout == "flight":
        n = 1200
        t = np.arange(n)
        P = np.cumsum(ar(n, .98, rng, 2), 0)
        temp = ar(n, .95, rng)[:, 0]
        meta = {"place": P, "time": t.astype(float), "temperature": temp, "instrument": np.array(list("ABC"))[rng.integers(0, 3, n)]}
        pat = {"time": ar(n, .95, rng)[:, 0]}
    number = "altitude" if layout == "map" else "temperature"
    pat[number] = z(temp) ** 2
    pat["instrument"] = np.array([rng.normal() for _ in "ABC"])
    c = cause.rstrip("*")
    if c == "none":
        p = 0
    elif c == "instrument":
        p = z(np.array([-1.2, 0, 1.2])[np.searchsorted(list("ABC"), meta["instrument"])])
    else:
        p = z(pat[c])
    return _shuffled(p, meta, rng)


def many_sites_or_labels(layout, cause, rng):
    """200 sites with 8 times each, or a temperature that acts differently for each instrument."""
    if layout == "many sites":
        S, T = 200, 8
        P = rng.uniform(0, 500, (S, 2))
        s, t = [a.ravel() for a in np.meshgrid(np.arange(S), np.arange(T), indexing="ij")]
        n = S * T
        temp = rng.normal(0, 4, S)[s] + rng.normal(0, 2, n)
        inst = np.array(list("ABC"))[rng.integers(0, 3, n)]
        p = {"none": 0, "site drift": ar(T, .9, rng, S)[t, s], "moving region": z(np.sin(P[s, 0] / 60 + t * 1.5))}[cause]
        meta = {"place": P[s], "time": t.astype(float), "temperature": temp, "instrument": inst}
    elif cause == "temperature by instrument":
        n = 1200
        temp = rng.normal(size=n)
        k = rng.integers(0, 3, n)
        p = z(np.array([-1., 0, 1])[k] * temp)
        meta = {"temperature": temp, "instrument": np.array(list("ABC"))[k], "time": rng.uniform(0, 1, n)}
    else:
        return basic(layout, cause, rng)
    return _shuffled(p, meta, rng, order_first=True)


def drift_and_labels(layout, cause, rng):
    """A slow drift in time with an unrelated temperature, 12 site types, and 30 x 40 place and time patterns."""
    n = 1200
    t = np.arange(n) * 1.
    letters = np.array(list("ABCDEFGHIJKL"))
    if layout == "drift":
        phi = float(cause.split()[0])
        e = z(ar(n, phi, rng)[:, 0])
        kind = cause.split()[1]
        temp = {"ar": ar(n, phi, rng)[:, 0], "trend": t / n + rng.normal(0, .1, n),
                "cycle": np.sin(2 * np.pi * t / 24) + rng.normal(0, .2, n),
                "season": np.sin(2 * np.pi * t / n) + rng.normal(0, .1, n)}[kind]
        meta = {"time": t, "temperature": temp}
        e = e + rng.normal(size=n)
    elif layout == "labels12":
        k = rng.integers(0, 12, n)
        meta = {"site type": letters[k], "temperature": rng.normal(size=n)}
        e = (z(rng.normal(size=12))[k] if cause == "label" else 0) + rng.normal(size=n)
    else:
        S, T = 30, 40
        P = rng.uniform(0, 500, (S, 2))
        s = np.repeat(np.arange(S), T)
        tt = np.tile(np.arange(T), S)
        meta = {"place": P[s], "time": tt * 1.}
        a, b = z(np.sin(P[s, 0] / 100)), z(np.sin(tt / 6))
        e = {"additive": (a + b) / np.sqrt(2), "drift": ar(T, .9, rng, S)[tt, s],
             "moving": z(np.sin(P[s, 0] / 150 + tt / 8))}[cause] + rng.normal(size=n)
    q = rng.permutation(n)
    return e[q], {k: x[q] for k, x in meta.items()}


def sat(u):
    """Mild saturation: 2.0 -> 1.7, 3.0 -> 2.0."""
    return 2.5 * np.tanh(u / 2.5)


def predictions(obs, e):
    """Bias +2 at the mean, slope about 0.8 near the centre, saturating."""
    return 12.0 + 0.8 * 3.0 * sat((obs - 10.0) / 3.0) + e


# ---- cases ------------------------------------------------------------------------------------------------------
# (generator, layout, planted pattern, truth). truth = (items that are true causes, items that follow from the
# cause, pair (A, B) that is the true cause or None). Any other item is tagged F.
def _case(gen, layout, cause, single=(), follow=(), pair=None):
    return (gen, layout, cause, (set(single), set(follow), pair))


CASES = [
    _case(basic, "stations", "none"),
    _case(basic, "stations", "place", ("place",)),
    _case(basic, "stations", "time", ("time",)),
    _case(basic, "stations", "temperature", ("temperature",), ("time", "place")),
    _case(basic, "stations", "instrument", ("instrument",)),
    _case(basic, "stations", "none*"),
    _case(basic, "stations", "place*", ("place",)),
    _case(basic, "stations", "instrument*", ("instrument",), ("place",)),
    _case(basic, "stations", "moving region", (), ("place", "time"), ("place", "time")),
    _case(basic, "stations", "site drift", (), ("time", "place"), ("time", "place")),
    _case(many_sites_or_labels, "many sites", "none"),
    _case(many_sites_or_labels, "many sites", "site drift", (), ("time", "place"), ("time", "place")),
    _case(many_sites_or_labels, "many sites", "moving region", (), ("place", "time"), ("place", "time")),
    _case(many_sites_or_labels, "labels", "temperature by instrument", (), ("temperature", "instrument"), ("temperature", "instrument")),
    _case(many_sites_or_labels, "series", "none"),
    _case(many_sites_or_labels, "series", "time", ("time",)),
    _case(many_sites_or_labels, "series", "temperature", ("temperature",), ("time",)),
    _case(many_sites_or_labels, "map", "none"),
    _case(many_sites_or_labels, "map", "place", ("place",)),
    _case(many_sites_or_labels, "map", "altitude", ("altitude",), ("place",)),
    _case(many_sites_or_labels, "flight", "none"),
    _case(many_sites_or_labels, "flight", "time", ("time",), ("place",)),
    _case(many_sites_or_labels, "flight", "temperature", ("temperature",), ("time", "place")),
]
for _phi in (".95", ".99"):
    for _kind in ("ar", "trend", "cycle", "season"):
        CASES.append(_case(drift_and_labels, "drift", f"{_phi} {_kind}", ("time",)))
CASES += [
    _case(drift_and_labels, "labels12", "label", ("site type",)),
    _case(drift_and_labels, "labels12", "none"),
    _case(drift_and_labels, "st", "additive", ("place", "time")),
    _case(drift_and_labels, "st", "drift", (), ("time", "place"), ("time", "place")),
    _case(drift_and_labels, "st", "moving", (), ("place", "time"), ("place", "time")),
]


def run_case(args):
    """One run of one case: returns what the library reported."""
    i, s = args
    gen, layout, cause, _ = CASES[i]
    rng = np.random.default_rng([11, i, s])
    e, meta = gen(layout, cause, rng)
    obs = rng.normal(10.0, 3.0, e.size)
    t0 = time.time()
    r = error_sources(predictions(obs, e), obs, near=meta, seed=int(rng.integers(0, 2 ** 31)))
    found = {k: (v["r"], v["detected"], v["inseparable_from"]) for k, v in r.correlations.items()}
    pair = None if r.pair_correlation is None else (r.pair_correlation["r"], r.pair_correlation["items"])
    return i, found, pair, time.time() - t0, float(r.shares["scatter"]), float(r.shares["nonlinearity"]), r.slope


def summarise_case(i, rows):
    """Mean r, detection rate and pair rate of one case, the printed line and the flags."""
    _, layout, cause, (truth, follow, pair) = CASES[i]
    items, flags, parts = {}, [], []
    for k in rows[0][1]:
        r = float(np.mean([x[1][k][0] for x in rows]))
        det = 100 * float(np.mean([x[1][k][1] for x in rows]))
        tag = "T" if k in truth else ("~" if k in follow else "F")
        ins = [b for x in rows for b in x[1][k][2]]
        with_ = {b: ins.count(b) for b in sorted(set(ins))}
        extra = "" if not ins else " [with " + ",".join(f"{b}({c})" for b, c in with_.items()) + "]"
        parts.append(f"{k}[{tag}] r={r:.2f} det={det:.0f}%{extra}")
        items[k] = {"tag": tag, "mean_r": r, "detected_percent": det, "inseparable_from_counts": with_}
        if tag == "T" and det < 90:
            flags.append(f"{layout}/{cause}: {k} detected only {det:.0f}%")
        if tag == "F" and det > 8:
            flags.append(f"{layout}/{cause}: false detection of {k} {det:.0f}%")
    got = [x[2] for x in rows if x[2] is not None]
    rate = 100 * len(got) / len(rows)
    counts = {}
    for g in got:
        counts[g[1]] = counts.get(g[1], 0) + 1
    where = ",".join(f"{a}|{b}({c})" for (a, b), c in sorted(counts.items()))
    right = 100 * sum(c for k, c in counts.items() if pair and set(k) == set(pair)) / len(rows)
    mean_pair_r = float(np.mean([g[0] for g in got])) if got else float("nan")
    if pair:
        parts.append(f"pair[T {pair[0]}|{pair[1]}] found {right:.0f}% (any pair {rate:.0f}%) r={mean_pair_r:.2f}")
        if right < 90:
            flags.append(f"{layout}/{cause}: pair {pair} found only {right:.0f}%")
    else:
        parts.append(f"pair[F] reported {rate:.0f}%" + (f" ({where})" if where else ""))
        if rate > 8:
            flags.append(f"{layout}/{cause}: false pair reported {rate:.0f}%")
    tail = (f"slope {np.mean([x[6] for x in rows]):.2f}, scatter {100 * np.mean([x[4] for x in rows]):.0f}%, "
            f"nonlin {100 * np.mean([x[5] for x in rows]):.0f}%, {np.mean([x[3] for x in rows]):.1f} s/run")
    line = f"{layout:10s} {cause:26s} " + " | ".join(parts) + " | " + tail
    summary = {"layout": layout, "pattern": cause, "items": items, "pair_expected": list(pair) if pair else None,
               "pair_right_percent": right if pair else None, "pair_any_percent": rate,
               "pair_counts": {f"{a}|{b}": c for (a, b), c in counts.items()}, "mean_pair_r": mean_pair_r}
    return line, flags, summary


def run_timing(args):
    """15 sites, 96 hourly values, true delay ``lag`` (0 or 2), a gap pattern, rows shuffled."""
    lag, gap, s = args
    rng = np.random.default_rng([lag, s])
    S, T = 15, 96
    site, t = [x.ravel() for x in np.meshgrid(np.arange(S), np.arange(T), indexing="ij")]
    base = (40 + rng.normal(0, 8, (S, 1)) + 10 * np.sin(2 * np.pi * (np.arange(T + 2) / 24) + rng.uniform(0, 1, (S, 1)))
            + rng.normal(0, 2, (S, T + 2)))
    obs = base[:, 2:].ravel()
    pred = (base[:, 2 - lag:T + 2 - lag] + rng.normal(0, 2, (S, T))).ravel()
    pred = 45 + 0.8 * 12 * np.tanh((pred - 40) / 12)       # bias, slope 0.8 and a mild saturation
    keep = np.ones(S * T, bool)
    times = t.copy().astype(float)
    if "%" in gap:
        keep = rng.random(S * T) >= float(gap.split("%")[0]) / 100
    if gap.startswith("one"):
        start = rng.integers(10, 60, S)[site]
        keep = (t < start) | (t >= start + 25)
    if gap == "separate days":
        times = t + (t // 24) * 24 * rng.integers(5, 40)
    q = rng.permutation(np.flatnonzero(keep))
    try:
        r = error_sources(pred[q], obs[q], max_lag=LAGS_MAX, seed=0, near={"time": times[q], "place": site[q]})
        with_near = (r.lag, r.n_used / q.size, r.shares["timing"], r.lag_at_edge)
    except ValueError as exc:
        with_near = (None, 0.0, 0.0, str(exc)[:60])
    try:
        without = error_sources(pred[q], obs[q], max_lag=LAGS_MAX, seed=0).lag   # rows shuffled, as a user without time would pass them
    except ValueError:
        without = None
    return lag, gap, with_near, without


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    timing_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    t0 = time.time()
    print(f"error_sources(..., near=...) on synthetic cases, {runs} runs each. Predictions = 12 + 2.4 * 2.5*tanh(u/2.5) + e, "
          "u = (obs - 10) / 3 (bias, slope 0.8, mild saturation).")
    print("tag T: true cause (should be detected, >= 90%); F: not a cause (false detection, <= 8%); ~: follows from the cause (not judged)\n")
    out = {"runs_per_case": runs, "runs_per_timing_case": timing_runs, "cases": [], "flags": [], "timing": []}
    with Pool(12) as pool:
        res = pool.map(run_case, [(i, s) for i in range(len(CASES)) for s in range(runs)], chunksize=2)
        for i in range(len(CASES)):
            line, flags, summary = summarise_case(i, [x for x in res if x[0] == i])
            print(line, flush=True)
            out["cases"].append(summary)
            out["flags"] += flags
        print(f"\nflags ({len(out['flags'])}):")
        for f in out["flags"]:
            print("  " + f)
        print(f"\nTiming on regular and gappy site records, true delay 0 or 2 steps, max_lag {LAGS_MAX}, {timing_runs} runs each; rows shuffled")
        jobs = [(lag, gap, s) for lag in (0, 2) for gap in GAPS for s in range(timing_runs)]
        gres = pool.map(run_timing, jobs, chunksize=2)
    for lag in (0, 2):
        for gap in GAPS:
            rows = [x for x in gres if x[0] == lag and x[1] == gap]
            mine, today = [x[2] for x in rows], [x[3] for x in rows]
            row = {"true_delay": lag, "gaps": gap,
                   "right_without_near_percent": 100 * float(np.mean([t == lag for t in today])),
                   "right_with_near_percent": 100 * float(np.mean([m[0] == lag for m in mine])),
                   "points_kept_percent": 100 * float(np.mean([m[1] for m in mine])),
                   "timing_share_percent": 100 * float(np.mean([m[2] for m in mine])),
                   "failed": int(sum(m[0] is None for m in mine))}
            out["timing"].append(row)
            print(f"true delay {lag}, {gap:22s} without near right {row['right_without_near_percent']:.0f}% | with near time and place right "
                  f"{row['right_with_near_percent']:.0f}%, points kept {row['points_kept_percent']:.0f}%, "
                  f"timing share {row['timing_share_percent']:.0f}%, failed {row['failed']}")
    print(f"\nall runs {time.time() - t0:.0f} s")
    path = Path(__file__).parent / "results" / "near_summary.json"
    path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
