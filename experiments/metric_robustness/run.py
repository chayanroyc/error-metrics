"""Compute every metric output with an ideal value for every damaged pair of every cell.

Usage: python run.py [--seeds 500] [--seed-start 1000] [--workers N] [--calibration]
Evaluation seeds are seed-start to seed-start + seeds - 1 (default 1000 to 1499).
--calibration uses seeds 100-109 and writes results/calibration_*.csv.gz and calibration_timing.csv.

EventScores and ClassScores need an event cutoff. They are computed at seven cutoffs taken from the
observations of each pair (see CUTOFFS), and the realized event share of every cutoff is stored next to them.
"""
import argparse
import gzip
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
# Default output arities for descriptive statistics absent from the ideal-value table.
NO_IDEAL = {
    "MEAN": ("MEAN[0]", "MEAN[1]"), "MEDIAN": ("MEDIAN[0]", "MEDIAN[1]"),
    "STD": ("STD",), "IQR": ("IQR",), "Gini": ("Gini",),
    # LR+ and DOR are infinite for a forecast without false alarms, so DiagRatios declares no finite best value.
    "DiagRatios": ("DiagRatios[0]", "DiagRatios[1]"),
}


def metric_columns():
    """All registered ideal-valued outputs, including those requiring arguments."""
    cols = []
    for ab in MetricRegistry.get_all_metrics():
        if ab in NO_IDEAL:
            if ab in _core._BEST_VALUES:
                raise ValueError(f"Review the newly declared ideal for {ab}")
            continue
        best = _core._BEST_VALUES[ab]
        if isinstance(best, tuple):
            cols.extend((ab, f"{ab}[{i}]", float(b)) for i, b in enumerate(best))
        else:
            cols.append((ab, ab, float(best)))
    return cols


# Event cutoffs of EventScores and ClassScores: tag -> (quantile of the observations, direction, intended event share).
# The median cutoff "p50above" keeps the original columns (np.median), the others add columns named
# like "EventScores@p10below[2]". Cutoffs with min_n above 0 run only in cells with at least that many points.
MEDIAN_TAG = "p50above"
CUTOFFS = {
    "p1below": (0.01, "below", 0.01), "p10below": (0.10, "below", 0.10), "p25below": (0.25, "below", 0.25),
    "p50above": (0.50, "above", 0.50), "p75above": (0.75, "above", 0.25), "p90above": (0.90, "above", 0.10),
    "p99above": (0.99, "above", 0.01),
}
MIN_N = {"p1below": 1000, "p99above": 1000}
EVENT_PARENTS = ("EventScores", "ClassScores")
# Column-parent name of a variant -> (registry metric, cutoff tag). The median cutoff has no variant.
THRESHOLD_VARIANTS = {f"{base}@{tag}": (base, tag) for tag in CUTOFFS if tag != MEDIAN_TAG for base in EVENT_PARENTS}
SHARE_COLS = [f"share@{tag}" for tag in CUTOFFS]


def base_parent(parent):
    """Registry name behind a parent, which may be a cutoff variant."""
    return THRESHOLD_VARIANTS[parent][0] if parent in THRESHOLD_VARIANTS else parent


def cutoff_column(col, tag):
    """Column of the same event output at a cutoff; the median cutoff and other metrics keep their column."""
    parent = col.split("[")[0]
    if tag is None or tag == MEDIAN_TAG or parent not in EVENT_PARENTS:
        return col
    return f"{parent}@{tag}{col[len(parent):]}"


def event_threshold(obs, tag):
    """Cutoff value of the observations. The median cutoff uses np.median as the original columns do."""
    return np.median(obs) if tag == MEDIAN_TAG else float(np.quantile(obs, CUTOFFS[tag][0]))


def event_share(obs, threshold, direction):
    """Share of the observations that are events under the inclusive cutoff rule."""
    return float(np.mean(obs >= threshold if direction == "above" else obs <= threshold))


def variant_columns():
    """Event outputs at the cutoffs other than the median, appended after the original columns."""
    cols = []
    for tag in CUTOFFS:
        if tag == MEDIAN_TAG:
            continue
        for base in EVENT_PARENTS:
            cols.extend((f"{base}@{tag}", f"{base}@{tag}[{i}]", float(b)) for i, b in enumerate(_core._BEST_VALUES[base]))
    return cols


COLS = metric_columns() + variant_columns()
REG = MetricRegistry.get_all_metrics()


def metric_value(parent, em, obs, threshold=None):
    """One metric on one pair. Event metrics use the median cutoff unless parent is a cutoff variant."""
    metric = REG[base_parent(parent)].function
    if parent in THRESHOLD_VARIANTS:
        tag = THRESHOLD_VARIANTS[parent][1]
        thr = event_threshold(em.observations, tag) if threshold is None else threshold
        return metric(em, threshold=thr, direction=CUTOFFS[tag][1])
    if parent in EVENT_PARENTS:
        return metric(em, threshold=np.median(em.observations))
    if parent == "PinballLoss":
        return metric(em, alpha=0.5)
    return metric(em)


def needs_order(parent):
    return TAXONOMY[base_parent(parent)]["properties"]["requires_time_order"]


def compute(pred, obs, arr, cell_n=None):
    """Dict column -> value for one pair; NaN where a metric fails, is undefined or not applicable.

    The result holds every column of COLS and then one realized event share per cutoff (SHARE_COLS).
    cell_n is the number of points of the cell: cutoffs with a minimum size above it are left NaN.
    The default None computes every cutoff.
    """
    out = {c: np.nan for _, c, _ in COLS}
    out.update({c: np.nan for c in SHARE_COLS})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            em = ErrorMetrics(pred, obs)
        except Exception:
            return out
        absent = {tag for tag, n in MIN_N.items() if cell_n is not None and cell_n < n}
        thresholds = {}
        for tag, (_, direction, _) in CUTOFFS.items():
            if tag in absent:
                continue
            try:
                thresholds[tag] = event_threshold(em.observations, tag)
                out[f"share@{tag}"] = event_share(em.observations, thresholds[tag], direction)
            except Exception:
                pass
        for parent in dict.fromkeys(p for p, _, _ in COLS):
            if needs_order(parent) and arr != "series":
                continue
            thr = None
            if parent in THRESHOLD_VARIANTS:
                thr = thresholds.get(THRESHOLD_VARIANTS[parent][1])
                if thr is None:
                    continue
            try:
                v = metric_value(parent, em, obs, thr)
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
    cell_n = int(np.prod(G.shape_of(cell[0], cell[1])))
    rows = [{"arr": cell[0], "size": cell[1], "marginal": cell[2], "seed": seed,
             "damage": dmg, "level": float(lv),
             "geff": G.shape_geff(obs, lv) if dmg == "shape" else np.nan,
             "outside": G.outside_share(cell, seed, pred / lv if dmg == "units" else pred),
             **compute(pred, obs, cell[0], cell_n)}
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
    if not a.calibration and (not seeds or seeds[0] < 1000 or seeds[-1] > 1499):
        ap.error("evaluation seeds must be within 1000-1499")
    prefix = "calibration_" if a.calibration else ""
    os.makedirs(RESULTS, exist_ok=True)
    t0 = time.time()
    # Flush each cell before starting the next. Holding every row as a dictionary
    # simultaneously costs far more memory than the numeric results themselves.
    timings = []
    row_count = 0
    with ProcessPoolExecutor(a.workers) as ex, gzip.open(os.path.join(RESULTS, prefix + "raw.csv.gz"), "wt", compresslevel=1) as stream:
        for cell in G.cells():
            jobs = ((cell, seed) for seed in seeds)
            batch = []
            for rows, timing in ex.map(cell_job, jobs, chunksize=2):
                batch.extend(rows)
                timings.append(timing)
            pd.DataFrame(batch).to_csv(stream, index=False, header=row_count == 0, float_format="%.12g")
            row_count += len(batch)
    timing = pd.DataFrame(timings)
    timing.to_csv(os.path.join(RESULTS, prefix + "timing.csv"), index=False, float_format="%.4f")
    wall = time.time() - t0
    with open(os.path.join(RESULTS, prefix + "wall_seconds.txt"), "w") as f:
        f.write(f"{wall:.1f} {a.workers} {len(seeds)}\n")
    print(row_count, "rows", f"wall {wall:.0f} s with {a.workers} workers, {len(seeds)} seeds", flush=True)


if __name__ == "__main__":
    main()
