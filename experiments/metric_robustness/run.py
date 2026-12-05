"""Compute every metric output with an ideal value for every damaged pair of every cell.

Usage: python run.py [--seeds 500] [--seed-start 1000] [--workers N] [--calibration]
Evaluation seeds are seed-start to seed-start + seeds - 1 (default 1000 to 1499).
--calibration uses seeds 100-109 and writes results/calibration_*.csv.gz and calibration_timing.csv.
"""
import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from error_metrics import ErrorMetrics, MetricRegistry
from error_metrics import core as _core
from error_metrics._taxonomy import TAXONOMY
import generate as G

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
# No ideal value (MEAN, MEDIAN, STD, IQR, Gini are not in _BEST_VALUES anyway) or needs arguments.
# INE runs with default arguments and has ideal values, so it is included.
EXCLUDED = {"MEAN", "MEDIAN", "STD", "IQR", "Gini", "EventScores", "PinballLoss"}


def metric_columns():
    """Ordered (parent, column, ideal) for every output with a stated ideal (as metric_selection/run.py)."""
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


COLS = metric_columns()


def needs_order(parent):
    return TAXONOMY[parent]["properties"]["requires_time_order"]


def compute(pred, obs, arr):
    """Dict column -> value for one pair; NaN where a metric fails, is undefined or not applicable."""
    reg = MetricRegistry.get_all_metrics()
    out = {c: np.nan for _, c, _ in COLS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            em = ErrorMetrics(pred, obs)
        except Exception:
            return out
        for parent in dict.fromkeys(p for p, _, _ in COLS):
            if needs_order(parent) and arr != "series":
                continue
            try:
                v = reg[parent].function(em)
            except Exception:
                continue
            if isinstance(v, tuple):
                for i, x in enumerate(v):
                    if f"{parent}[{i}]" in out:
                        out[f"{parent}[{i}]"] = float(x)
            elif parent in out:
                out[parent] = float(v)
    return out


def cell_job(args):
    cell, seed = args
    t = time.perf_counter()
    rows = [{"arr": cell[0], "size": cell[1], "marginal": cell[2], "seed": seed,
             "damage": dmg, "level": float(lv),
             "geff": G.shape_geff(obs, lv) if dmg == "shape" else np.nan,
             "outside": G.outside_share(cell, seed, pred),
             **compute(pred, obs, cell[0])}
            for dmg, lv, obs, pred in G.make_pairs(cell, seed)]
    return rows, {"cell": G.cell_name(cell), "seed": seed, "seconds": time.perf_counter() - t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=500)
    ap.add_argument("--seed-start", type=int, default=G.EVAL_SEED_START)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--calibration", action="store_true", help="seeds 100-109, files prefixed calibration_")
    a = ap.parse_args()
    seeds = list(G.CALIBRATION_SEEDS) if a.calibration else list(range(a.seed_start, a.seed_start + a.seeds))
    prefix = "calibration_" if a.calibration else ""
    os.makedirs(RESULTS, exist_ok=True)
    t0 = time.time()
    jobs = [(c, s) for c in G.cells() for s in seeds]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(cell_job, jobs, chunksize=2))
    df = pd.DataFrame([r for rows, _ in res for r in rows])
    df.to_csv(os.path.join(RESULTS, prefix + "raw.csv.gz"), index=False, float_format="%.12g", compression="gzip")
    timing = pd.DataFrame([t for _, t in res])
    timing.to_csv(os.path.join(RESULTS, prefix + "timing.csv"), index=False, float_format="%.4f")
    wall = time.time() - t0
    with open(os.path.join(RESULTS, prefix + "wall_seconds.txt"), "w") as f:
        f.write(f"{wall:.1f} {a.workers} {len(seeds)}\n")
    print(df.shape, f"wall {wall:.0f} s with {a.workers} workers, {len(seeds)} seeds", flush=True)


if __name__ == "__main__":
    main()
