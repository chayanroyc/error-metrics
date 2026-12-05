"""Compute every metric output for every simulated pair. Writes results/*.csv.gz.

Usage: python run.py [--seeds 20] [--mixtures 600] [--workers N] [--lengths 50 365 3650]
"""
import argparse
import itertools
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from error_metrics import ErrorMetrics, MetricRegistry
from error_metrics import core as _core
import generate as G

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
EXCLUDED = {"MEAN", "MEDIAN", "STD", "IQR", "Gini"}  # no fixed ideal (see _BEST_VALUES)
# PeakTiming was added after this experiment ran; its default window and distance (3, 100)
# do not suit the 365-step season here, so the stored results keep the original 143 outputs.
EXCLUDED.add("PeakTiming")
# MSPAEF, SPAEF and Esp were also added after this experiment ran.
EXCLUDED.update({"MSPAEF", "SPAEF", "Esp", "WASPAEF"})
# EventScores, ClassScores, DiagRatios and PinballLoss were also added after this experiment ran; each needs an
# argument (threshold, alpha), so none has a default call.
EXCLUDED.update({"EventScores", "ClassScores", "DiagRatios", "PinballLoss"})
# INE is not among the 143 stored outputs either.
EXCLUDED.add("INE")


def metric_columns():
    """Ordered (parent, column, ideal) for every output with a stated ideal."""
    cols = []
    for ab in MetricRegistry.get_all_metrics():
        if ab in EXCLUDED or ab not in _core._BEST_VALUES:
            continue
        best = _core._BEST_VALUES[ab]
        if isinstance(best, tuple):
            cols.extend((ab, f"{ab}[{i}]", float(b)) for i, b in enumerate(best))
        else:
            cols.append((ab, ab, float(best)))
    return cols


COLS = None


def compute(pred, obs):
    """Dict column -> value for one pair, NaN where a metric fails or is undefined."""
    global COLS
    if COLS is None:
        COLS = metric_columns()
    reg = MetricRegistry.get_all_metrics()
    out = {c: np.nan for _, c, _ in COLS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        em = ErrorMetrics(pred, obs)
        for parent in dict.fromkeys(p for p, _, _ in COLS):
            try:
                v = reg[parent].function(em)
            except Exception:
                continue
            if isinstance(v, tuple):
                for i, x in enumerate(v):
                    if f"{parent}[{i}]" in out:
                        out[f"{parent}[{i}]"] = float(x)
            elif f"{parent}" in out:
                out[parent] = float(v)
    return out


def single_job(args):
    dtype, n, seed = args
    rows = []
    for err, side, lv in G.conditions():
        obs, pred = G.single_error_series(dtype, n, seed, err, lv)
        rows.append({"dtype": dtype, "n": n, "seed": seed, "error": err, "side": side,
                     "level": lv, **compute(pred, obs)})
    return rows


def cinkus_job(args):
    """Bad-good: one error at its high level. Bad-bad: that error plus a second one."""
    dtype, n, seed = args
    obs = G.base_series(dtype, n, seed)
    rng = np.random.default_rng([seed, n, 0 if dtype == "P" else 1, 3])
    high = G.high_levels(rng)
    rows = []
    for e in G.ERRORS:
        pred = G.apply_errors(obs, dtype, np.random.default_rng([seed, n, 31, G.ERRORS.index(e)]),
                              **{e: high[e]})
        rows.append({"dtype": dtype, "n": n, "seed": seed, "first": e, "second": "none", **compute(pred, obs)})
    for e1, e2 in itertools.combinations(G.ERRORS, 2):
        pred = G.apply_errors(obs, dtype, np.random.default_rng([seed, n, 32, G.ERRORS.index(e1), G.ERRORS.index(e2)]),
                              **{e1: high[e1], e2: high[e2]})
        rows.append({"dtype": dtype, "n": n, "seed": seed, "first": e1, "second": e2, **compute(pred, obs)})
    return rows


def mixture_job(args):
    dtype, n, idx = args
    rng = np.random.default_rng([idx, n, 0 if dtype == "P" else 1, 4])
    lv = G.mixture_levels(rng)
    obs = G.base_series(dtype, n, 10_000 + idx)
    pred = G.apply_errors(obs, dtype, rng, **lv)
    return [{"dtype": dtype, "n": n, "mix": idx, "t_offset": lv["offset"],
             "t_loga": float(np.log(lv["amplitude"])), "t_timing": lv["timing"],
             "t_noise": lv["noise"], "t_outliers": lv["outliers"], "t_shape": lv["shape"],
             **compute(pred, obs)}]


def profile(lengths):
    """Time each metric once per length (the step-1 profile)."""
    reg = MetricRegistry.get_all_metrics()
    rows = []
    for n in lengths:
        obs = G.base_series("P", n, 0)
        pred = G.apply_errors(obs, "P", np.random.default_rng(0), noise=0.4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            em = ErrorMetrics(pred, obs)
            for ab, mi in reg.items():
                t = time.perf_counter()
                try:
                    mi.function(em)
                except Exception:
                    pass
                rows.append({"metric": ab, "n": n, "seconds": time.perf_counter() - t})
    return pd.DataFrame(rows)


def run_jobs(fn, jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return [r for chunk in ex.map(fn, jobs, chunksize=4) for r in chunk]


def save(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, name), index=False, float_format="%.9g", compression="gzip")
    print(name, df.shape, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--mixtures", type=int, default=600)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--lengths", type=int, nargs="+", default=list(G.LENGTHS))
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    t0 = time.time()
    prof = profile(a.lengths)
    prof.to_csv(os.path.join(RESULTS, "profile_seconds.csv"), index=False)
    print("slowest per length:\n", prof.sort_values("seconds", ascending=False).groupby("n").head(3).to_string(), flush=True)
    grid = [(d, n, s) for d in G.DTYPES for n in a.lengths for s in range(a.seeds)]
    save(run_jobs(single_job, grid, a.workers), "single.csv.gz")
    save(run_jobs(cinkus_job, grid, a.workers), "cinkus.csv.gz")
    mix = [(d, n, i) for d in G.DTYPES for n in a.lengths for i in range(a.mixtures)]
    save(run_jobs(mixture_job, mix, a.workers), "mixtures.csv.gz")
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
