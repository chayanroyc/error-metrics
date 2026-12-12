"""Stability of the metric-robustness decision: threshold changes and seed resampling.

Usage: python sensitivity.py [--check thresholds|seeds|both] [--raw PATH] [--out DIR] [--B N|auto]
                             [--rng-seed N] [--workers N]
Reads results/raw.csv.gz and writes sensitivity_thresholds.json and sensitivity_seeds.json to results/.

Both checks reuse the scoring and the five-step winner rule of analyse.py. Each draw below is one
decision over all cells and all ten questions. Event questions use (cell, cutoff) units as in analyse.py.

Thresholds: R1 defined share (DEFINED_MIN), R2 react share (REACT_MIN) and R3 ignore ratio (IGNORE_MAX) change
one at a time, two values each. The event-unit constants TABLE_CHANGE_MIN and SHARE_RATIO stay fixed.

Seeds: the seeds of the run are drawn with replacement (as many draws as seeds, one draw set per replicate,
shared by every cell and question). A seed drawn twice counts twice in every share, median and count.
Chain screening and the stress evidence are recomputed on each resample.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import queue
import time
import traceback

import numpy as np

import analyse as A
import generate as G

RNG_SEED = 20261212
TARGET_B = 200
BUDGET_SECONDS = 30 * 60   # B shrinks when the target B would take longer than this
PILOT_CELLS = 5            # cells timed on one replicate to project the wall time of a run
PARALLEL_EFFICIENCY = 0.8  # share of the ideal speed-up assumed for the projection
PILOT_REPEATS = 2          # replicates timed per pilot cell (different draws)
PILOT_MARGIN = 1.5         # the pilot cells are the first cells of the file, so the projection gets a margin
# (label, constant name in analyse.py, evaluate_cell keyword, tested values); one value changes at a time
THRESHOLD_VARIANTS = [("R1 defined share", "DEFINED_MIN", "defined_min", (0.98, 0.995)),
                      ("R2 react share", "REACT_MIN", "react_min", (0.85, 0.95)),
                      ("R3 ignore ratio", "IGNORE_MAX", "ignore_max", (0.05, 0.2))]
FIELDS = ("worst_r2_share", "worst_r3_ratio", "finite_share", "outlier_rank_shift", "near_zero_rank_shift")


def cell_stream(path, allowed=range(1000, 1500)):
    """(cell, M, shares, seeds) per cell of a raw file, each as in analyse.py. Checks the cell set and that the seeds lie in allowed."""
    all_cells = G.cells()
    allowed = set(allowed)
    seen, seeds = set(), None
    for cell, sub in A.raw_cells(path):
        if cell in seen or cell not in all_cells:
            raise ValueError(f"unexpected or repeated cell {cell}")
        seen.add(cell)
        cell_seeds = sorted(int(s) for s in sub.seed.unique())
        if seeds is None:
            seeds = cell_seeds
            if not set(seeds) <= allowed:
                raise ValueError("unexpected seeds for this analysis")
        if cell_seeds != seeds:
            raise ValueError(f"incomplete seed set in {cell}")
        M, shares = A.cell_matrices(sub), A.share_matrices(sub)
        del sub
        yield cell, M, shares, seeds
    if seen != set(all_cells):
        raise ValueError("incomplete raw cell set")


def resample(M, shares, idx):
    """Rows idx of every matrix. The rows are sorted by seed, so one idx is one set of drawn seeds for all keys."""
    return {k: v[idx] for k, v in M.items()}, {k: v[idx] for k, v in shares.items()}


def draw_indices(n_seeds, B, rng_seed):
    """B index arrays of n_seeds draws with replacement, all from one generator (independent of the worker count)."""
    rng = np.random.default_rng(rng_seed)
    return [rng.integers(0, n_seeds, size=n_seeds) for _ in range(B)]


def trim(res):
    """Drop the per-failure diagnostics, which the decision never reads, so many draws fit in memory."""
    for records in res.values():
        for r in records.values():
            r["failures"].clear()
            r["diagnostic_min_step_share"].clear()
            r["restricted_probe_rank_shifts"].clear()
            r["probe_finite_share"].clear()


def merge_results(into, other):
    """Combine the records of two sets of cells: counts add, shares take the minimum, shifts the maximum."""
    for q, records in other.items():
        for col, r in records.items():
            t = into[q][col]
            for field in ("n_na", "failed_cells", "n_units"):
                if field in r:
                    t[field] += r[field]
            t["worst_r2_share"] = min(t["worst_r2_share"], r["worst_r2_share"])
            t["finite_share"] = min(t["finite_share"], r["finite_share"])
            for field in ("worst_r3_ratio", "outlier_rank_shift", "near_zero_rank_shift"):
                t[field] = max(t[field], r[field])


class Accumulator:
    """Scores cells under a list of configs. A config is {"name", "thresholds", "idx"}: idx None keeps every seed once."""

    def __init__(self, scored, configs):
        self.scored, self.configs = scored, configs
        self.res = [A.new_results(scored) for _ in configs]

    def add_cell(self, cell, M, shares):
        for cfg, res in zip(self.configs, self.res):
            Mc, sc = (M, shares) if cfg["idx"] is None else resample(M, shares, cfg["idx"])
            A.score_cell(res, cell, Mc, sc, self.scored, [], {q: {} for q in A.EVENT_QUESTIONS}, cfg["thresholds"])
            trim(res)


def worker(cells, out, scored, configs):
    try:
        acc = Accumulator(scored, configs)
        while (item := cells.get()) is not None:
            acc.add_cell(*item)
        out.put(("ok", acc.res))
    except BaseException:
        out.put(("error", traceback.format_exc()))


def score_all(items, scored, configs, workers):
    """Records per config over all cells of items (an iterable of (cell, M, shares)); cells go to workers in turn."""
    if workers <= 1:
        acc = Accumulator(scored, configs)
        for item in items:
            acc.add_cell(*item)
        return acc.res
    ctx = mp.get_context("spawn")
    cells, out = ctx.Queue(maxsize=workers), ctx.Queue()
    procs = [ctx.Process(target=worker, args=(cells, out, scored, configs)) for _ in range(workers)]
    for p in procs:
        p.start()

    def put(item):
        while True:
            try:
                return cells.put(item, timeout=2)
            except queue.Full:
                if not any(p.is_alive() for p in procs):
                    raise RuntimeError("all workers stopped")

    try:
        for item in items:
            put(item)
        for _ in procs:
            put(None)
        merged = None
        for _ in procs:
            while True:
                try:
                    status, payload = out.get(timeout=5)
                    break
                except queue.Empty:
                    if not any(p.is_alive() for p in procs):
                        raise RuntimeError("workers stopped without a result")
            if status != "ok":
                raise RuntimeError(f"worker failed:\n{payload}")
            if merged is None:
                merged = payload
            else:
                for total, part in zip(merged, payload):
                    merge_results(total, part)
        return merged
    finally:
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()


def outcome(res):
    """{question: {"winner", "tie", "decided_by"}} of the records res (consumed: reported-only outputs are removed)."""
    A.finish_results(res)
    return {q: {"winner": d["winner"], "tie": d["tie"], "decided_by": d["decided_by"]}
            for q, d in A.decisions(res).items()}


def same_decision(a, b):
    return a["winner"] == b["winner"] and a["tie"] == b["tie"]


def time_replicate(items, scored, n_draw, repeats=PILOT_REPEATS, rng_seed=RNG_SEED + 1):
    """Mean seconds one resampled replicate takes on each cell of items (single process). n_draw is the number of rows drawn."""
    rng = np.random.default_rng(rng_seed)
    seconds = []
    for cell, M, shares in items:
        times = []
        for _ in range(repeats):
            idx = rng.integers(0, len(next(iter(M.values()))), size=n_draw)
            t0 = time.perf_counter()
            Mc, sc = resample(M, shares, idx)
            A.score_cell(A.new_results(scored), cell, Mc, sc, scored, [], {q: {} for q in A.EVENT_QUESTIONS})
            times.append(time.perf_counter() - t0)
        seconds.append(float(np.mean(times)))
    return seconds


def choose_B(seconds_per_cell, n_cells, workers, n_fixed_configs, target=TARGET_B, budget=BUDGET_SECONDS):
    """Largest B up to target whose projected wall time (replicates plus the fixed configs) fits the budget."""
    per_replicate = float(np.mean(seconds_per_cell)) * n_cells * PILOT_MARGIN / (max(workers, 1) * PARALLEL_EFFICIENCY)
    fit = math.floor(budget / per_replicate) - n_fixed_configs
    B = max(1, min(target, fit))
    reason = (f"B = {target} fits the {budget / 60:.0f} minute budget" if fit >= target else
              f"B = {target} would take about {(target + n_fixed_configs) * per_replicate / 60:.0f} minutes, "
              f"over the {budget / 60:.0f} minute budget")
    return B, per_replicate, reason


def thresholds_report(base, results, n_seeds):
    base_values = {const: getattr(A, const) for _, const, _, _ in THRESHOLD_VARIANTS}
    variants = []
    for name, outcomes in results:
        label, const, value = name
        questions = {q: {**o, "differs_from_base": not same_decision(o, base[q])} for q, o in outcomes.items()}
        variants.append({"rule": label, "constant": const, "value": value, "base_value": base_values[const],
                         "n_questions_differing": sum(v["differs_from_base"] for v in questions.values()),
                         "questions": questions})
    return {"description": "Decision rerun with one threshold changed at a time. A tie lists the tied families.",
            "n_seeds": n_seeds, "base_thresholds": base_values,
            "fixed": {"TABLE_CHANGE_MIN": A.TABLE_CHANGE_MIN, "SHARE_RATIO": A.SHARE_RATIO,
                      "note": "the R2 variants change REACT_MIN only; the event-unit table gate keeps its own 0.90"},
            "base": base, "variants": variants}


def seeds_report(base, outcomes, meta):
    questions = {}
    for q in A.QUESTIONS:
        wins, ties, undecided, same = {}, {}, 0, 0
        for o in outcomes:
            d = o[q]
            same += same_decision(d, base[q])
            if d["winner"]:
                wins[d["winner"]] = wins.get(d["winner"], 0) + 1
            elif d["tie"]:
                key = " | ".join(d["tie"])
                ties[key] = ties.get(key, 0) + 1
            else:
                undecided += 1
        n = len(outcomes)
        order = lambda counts: {k: v / n for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))}
        questions[q] = {"base_winner": base[q]["winner"], "base_tie": base[q]["tie"],
                        "win_share": order(wins), "tie_share": sum(ties.values()) / n, "tie_sets": order(ties),
                        "no_decision_share": undecided / n, "same_as_base_share": same / n}
    return {"description": ("Seeds drawn with replacement from the run's seeds, as many draws as seeds. "
                            "One draw set per replicate is shared by every cell and question, and a seed drawn "
                            "twice counts twice. Families are named as in analyse.py: the sorted members joined by ' / '."),
            **meta, "base": base, "questions": questions}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", choices=["thresholds", "seeds", "both"], default="both")
    ap.add_argument("--raw", default=os.path.join(A.RESULTS, "raw.csv.gz"))
    ap.add_argument("--out", default=A.RESULTS)
    ap.add_argument("--B", default="auto", help="replicates, or auto: up to --target-B within the time budget")
    ap.add_argument("--target-B", type=int, default=TARGET_B)
    ap.add_argument("--budget-minutes", type=float, default=BUDGET_SECONDS / 60,
                    help="auto B shrinks until the projected wall time fits this budget")
    ap.add_argument("--rng-seed", type=int, default=RNG_SEED)
    ap.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 1))
    a = ap.parse_args()
    start = time.perf_counter()
    A.check_formula_families()
    sd_ratio, _ = A.tuple_components_check()
    cand = A.candidates(sd_ratio)
    A.coverage(cand)
    scored = {q: cols + (A.REPORTED_ONLY if q == A.REPORTED_QUESTION else []) for q, cols in cand.items()}
    do_thresholds, do_seeds = a.check in ("thresholds", "both"), a.check in ("seeds", "both")
    stream = cell_stream(a.raw)
    head = [next(stream)]
    n_seeds, seeds = len(head[0][3]), head[0][3]
    n_cells = len(G.cells())
    configs = [{"name": "base", "thresholds": {}, "idx": None}]
    variants = [(label, const, value) for label, const, _, values in THRESHOLD_VARIANTS for value in values]
    if do_thresholds:
        kw = {const: keyword for _, const, keyword, _ in THRESHOLD_VARIANTS}
        configs += [{"name": v, "thresholds": {kw[v[1]]: v[2]}, "idx": None} for v in variants]
    meta = {"n_seeds": n_seeds, "seeds": [seeds[0], seeds[-1]], "rng_seed": a.rng_seed, "target_B": a.target_B}
    if do_seeds:
        if a.B == "auto":
            head += [next(stream) for _ in range(PILOT_CELLS - 1)]
            seconds = time_replicate([h[:3] for h in head], scored, n_seeds)
            budget = a.budget_minutes * 60
            B, per_replicate, reason = choose_B(seconds, n_cells, a.workers, len(configs), a.target_B, budget)
            meta["timing"] = {"pilot_cells": [G.cell_name(h[0]) for h in head],
                              "pilot_seconds_per_cell_replicate": [round(s, 3) for s in seconds],
                              "workers": a.workers, "parallel_efficiency": PARALLEL_EFFICIENCY,
                              "pilot_margin": PILOT_MARGIN, "budget_seconds": budget,
                              "projected_seconds_per_replicate": round(per_replicate, 2)}
        else:
            B, reason = int(a.B), f"B = {int(a.B)} set with --B"
        meta.update(B=B, B_reason=reason)
        configs += [{"name": ("replicate", b), "thresholds": {}, "idx": idx}
                    for b, idx in enumerate(draw_indices(n_seeds, B, a.rng_seed))]
        print(f"B = {B}: {reason}")

    def items():
        for h in head:
            yield h[:3]
        for h in stream:
            yield h[:3]

    results = score_all(items(), scored, configs, a.workers)
    outcomes = [outcome(r) for r in results]
    base = outcomes[0]
    os.makedirs(a.out, exist_ok=True)
    if do_thresholds:
        n_var = len(variants)
        report = thresholds_report(base, list(zip(variants, outcomes[1:1 + n_var])), n_seeds)
        with open(os.path.join(a.out, "sensitivity_thresholds.json"), "w") as f:
            json.dump(report, f, indent=1)
        for v in report["variants"]:
            changed = [q for q, d in v["questions"].items() if d["differs_from_base"]]
            print(f"{v['rule']} {v['value']} (base {v['base_value']}): differs in {changed or 'no question'}")
    if do_seeds:
        meta["wall_seconds"] = round(time.perf_counter() - start, 1)
        report = seeds_report(base, outcomes[len(outcomes) - meta["B"]:], meta)
        with open(os.path.join(a.out, "sensitivity_seeds.json"), "w") as f:
            json.dump(report, f, indent=1)
        for q, d in report["questions"].items():
            top = next(iter(d["win_share"].items()), (None, 0))
            print(f"{q}: base {d['base_winner'] or d['base_tie']}; top family {top[0]} {top[1]:.3f}; "
                  f"tie {d['tie_share']:.3f}; same as base {d['same_as_base_share']:.3f}")


if __name__ == "__main__":
    main()
