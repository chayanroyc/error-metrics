"""Rules R1 to R3 per (output, question, cell) and the winner per question.

Usage: python analyse.py [--calibration]
Reads results/raw.csv.gz (or calibration_raw.csv.gz), writes results/summary.json and
results/failed_cells_by_output.csv (or the calibration_ versions).
"""
# R2 two-point rule, overall [0]-only and the README-order tie step were set after the calibration run on seeds 100-109 and before the full run.
# ---------------------------------------------------------------------------
# DECISION THRESHOLDS. Fixed before any results were inspected. Do not tune.
# ---------------------------------------------------------------------------
DEFINED_MIN = 0.99      # R1: m finite in at least this share of the pairs used by the question
REACT_MIN = 0.90        # R2: share of seeds in which d rises at each step (and sign of bias is right)
IGNORE_MAX = 0.1        # R3: median shift under a must-ignore damage <= this x the target's median shift
WILSON_Z = 1.96         # Wilson 95 % lower bound is reported next to the R2 share
# Winner order: (1) fewest failed cells (2) fewest requires_* flags true (3) outlier sensitivity
# low < moderate < high (4) scalar output before tuple component (5) README order. Else a TIE.
OUTLIER_RANK = {"low": 0, "moderate": 1, "high": 2}
STEPS = ("fewest failed cells", "fewest requires_* flags", "outlier sensitivity", "scalar before tuple component",
         "README order")
# Step 5: among outputs still tied, the one listed first in the README "I want to know..." row of the question.
README_ROW = {
    "bias": ["MB", "MBF", "MFB"],
    "spread": [],
    "distribution": ["KLD", "PHI", "SUSE", "AD"],
    "pattern": ["R", "SpearmanR", "KendallTau", "LCCC", "dCor", "KGE"],
    "error size": ["MAE", "RMSE", "MedAE", "ME"],
    "overall": ["NSE", "KGE", "KGE2012", "KGEdp", "WIA", "LCE", "DE"],
}
# ---------------------------------------------------------------------------

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

import generate as G
from run import COLS, RESULTS, needs_order
from error_metrics import MetricRegistry
from error_metrics._taxonomy import TAXONOMY

PARENT = {c: p for p, c, _ in COLS}
IDEAL = np.array([i for _, _, i in COLS])
NAMES = [c for _, c, _ in COLS]
REG = MetricRegistry.get_all_metrics()

# question -> (target damages, must-ignore damages)
QUESTIONS = {
    "bias": (["offset"], ["noise"]),
    "spread": (["amplitude"], ["noise"]),
    "distribution": (["shape", "amplitude"], ["noise"]),
    "pattern": (["noise", "shift"], ["offset", "amplitude", "shape"]),
    "error size": (["scaling", "offset"], []),
    "overall": (["offset", "amplitude", "shape", "noise", "shift"], []),
}


def _parents(aspect=None, units=None):
    out = [p for p, t in TAXONOMY.items() if p in PARENT.values()
           and (aspect is None or t["aspect"] == aspect) and (units is None or t["properties"]["units"] == units)]
    return out


def is_overall_score(col):
    """Scalar output, or component [0] of a tuple whose docstring Returns line names [0] as the metric itself."""
    if "[" not in col:
        return True
    if not col.endswith("[0]"):
        return False
    ret = [l for l in (REG[PARENT[col]].function.__doc__ or "").splitlines() if l.strip().startswith("Returns")]
    return bool(ret) and ret[0].split("(", 1)[-1].split(",")[0].strip() == PARENT[col]


def candidates():
    """question -> list of output columns (group membership by taxonomy aspect; see the spec)."""
    by = lambda parents: [c for p, c, _ in COLS if p in parents]
    eff = [a for a, m in REG.items() if m.function.__module__.endswith("efficiency")]
    acc_data = [p for p in _parents("accuracy") if TAXONOMY[p]["properties"]["units"] == "data"]
    return {
        "bias": by(_parents("bias")),
        "spread": by(_parents("spread")) + ["KGE[2]", "KGE2012[2]", "KGEdp[2]"],  # alpha: SD ratio (KGE2012: CV ratio)
        "distribution": by(_parents("distribution_shape")),
        "pattern": by(_parents("association")),
        "error size": by(acc_data),
        "overall": [c for c in by(set(_parents("composite")) | set(eff)) if is_overall_score(c)],
    }


def applicable(col, arr):
    return not (needs_order(PARENT[col]) and arr != "series")


def chains(damage, arr):
    """[(side, [keys])]: keys run from the neutral pair outward; key = (damage, level)."""
    und = ("undamaged", 0.0)
    if damage in ("offset", "amplitude", "shape"):
        return [(s, [und] + [(damage, float(l)) for l in G.LEVELS[damage][s]]) for s in ("neg", "pos")]
    if damage == "noise":
        return [("both", [und] + [("noise", float(s)) for s in G.LEVELS["noise"]["both"]])]
    if damage == "shift":
        return [("both", [("shift_ref", 1.0)] + [("shift", float(k)) for k in G.LEVELS["shift"]["both"]])] \
            if arr in G.ORDERED else []
    if damage == "scaling":
        return [("both", [("noise", G.SCALING_BASE_NOISE)] + [("scaling", float(c)) for c in G.LEVELS["scaling"]["both"]])]
    raise ValueError(damage)


def base_key(key):
    return ("shift_ref", key[1]) if key[0] == "shift" else ("undamaged", 0.0)


def wilson_lower(p, n):
    return (p + WILSON_Z ** 2 / (2 * n) - WILSON_Z * np.sqrt(p * (1 - p) / n + WILSON_Z ** 2 / (4 * n * n))) \
        / (1 + WILSON_Z ** 2 / n)


def cell_matrices(df):
    """(damage, level) -> seeds x outputs array, seeds sorted."""
    out = {}
    for (dmg, lv), g in df.groupby(["damage", "level"]):
        out[(dmg, round(float(lv), 6))] = g.sort_values("seed")[NAMES].to_numpy(float)
    return out


def evaluate_cell(M, arr, question, cols_idx):
    """Failures {col index: [(rule, detail)]} and the old step-by-step share (diagnostic only) per output."""
    targets, ignores = QUESTIONS[question]
    tch = [(t, s, k) for t in targets for s, k in chains(t, arr)]
    ich = [(t, s, k) for t in ignores for s, k in chains(t, arr)]
    used = {("undamaged", 0.0)} | {k for _, _, ks in tch + ich for k in ks}
    fails = {j: [] for j in cols_idx}
    diag = {j: {} for j in cols_idx}
    ix = np.array(cols_idx)
    ideal = IDEAL[ix]
    S = M[("undamaged", 0.0)].shape[0]
    # R1
    fin = np.mean(np.concatenate([np.isfinite(M[k][:, ix]) for k in used], axis=0), axis=0)
    for a, j in enumerate(cols_idx):
        if fin[a] < DEFINED_MIN:
            fails[j].append(("R1 defined", {"finite_share": round(float(fin[a]), 4)}))
    # R2: two points per target damage and side (smallest level against neutral, largest against smallest)
    for dmg, side, keys in tch:
        D = [np.abs(M[k][:, ix] - ideal) for k in keys]
        with np.errstate(invalid="ignore"):
            steps = np.min([np.mean(D[i] > D[i - 1], axis=0) for i in range(1, len(keys))], axis=0)
            pairs = [("smallest vs neutral", keys[0][1], keys[1][1], np.mean(D[1] > D[0], axis=0)),
                     ("largest vs smallest", keys[1][1], keys[-1][1], np.mean(D[-1] > D[1], axis=0))]
        for a, j in enumerate(cols_idx):
            diag[j][f"{dmg}/{side}"] = round(float(steps[a]), 3)
        for point, lo, hi, frac in pairs:
            for a, j in enumerate(cols_idx):
                if frac[a] < REACT_MIN:
                    fails[j].append(("R2 reacts", {"damage": dmg, "side": side, "point": point, "from": lo, "to": hi,
                                                   "share": round(float(frac[a]), 3),
                                                   "wilson_lower": round(float(wilson_lower(frac[a], S)), 3)}))
        if question == "bias":
            for k in keys[1:]:
                with np.errstate(invalid="ignore"):
                    frac = np.mean(np.sign(M[k][:, ix] - ideal) == np.sign(k[1]), axis=0)
                for a, j in enumerate(cols_idx):
                    if frac[a] < REACT_MIN:
                        fails[j].append(("R2 reacts (sign)", {"b": k[1], "share": round(float(frac[a]), 3),
                                                              "wilson_lower": round(float(wilson_lower(frac[a], S)), 3)}))
    # R3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idmg, iside, ikeys in ich:
            ig = np.nanmedian(np.abs(M[ikeys[-1]][:, ix] - M[base_key(ikeys[-1])][:, ix]), axis=0)
            for tdmg, tside, tkeys in tch:
                tg = np.nanmedian(np.abs(M[tkeys[-1]][:, ix] - M[base_key(tkeys[-1])][:, ix]), axis=0)
                for a, j in enumerate(cols_idx):
                    if not (tg[a] > 0 and ig[a] <= IGNORE_MAX * tg[a]):
                        fails[j].append(("R3 ignores", {"ignored": f"{idmg}/{iside}", "target": f"{tdmg}/{tside}",
                                                        "ignored_median_shift": float(ig[a]),
                                                        "target_median_shift": float(tg[a])}))
    return fails, diag


def flags(col):
    p = TAXONOMY[PARENT[col]]["properties"]
    return sum(bool(v) for k, v in p.items() if k.startswith("requires_"))


def sort_key(rec):
    col = rec["output"]
    p = TAXONOMY[PARENT[col]]["properties"]
    return (rec["failed_cells"], flags(col), OUTLIER_RANK[p["outlier_sensitivity"]], int("[" in col))


def decide(records, question):
    ordered = sorted(records, key=sort_key)
    best = sort_key(ordered[0])
    tied = [r["output"] for r in ordered if sort_key(r) == best]
    if len(tied) > 1:
        row = README_ROW[question]
        listed = sorted((row.index(PARENT[c]), c) for c in tied if PARENT[c] in row)
        if not listed:
            return {"winner": None, "tie": tied, "decided_by": "TIE after all five steps"}
        return {"winner": listed[0][1], "tie": [], "tied_before_step_5": tied, "decided_by": STEPS[4]}
    nxt = sort_key(ordered[1]) if len(ordered) > 1 else None
    step = next((i for i in range(4) if nxt is None or best[i] != nxt[i]), 3)
    return {"winner": ordered[0]["output"], "tie": [], "decided_by": STEPS[step]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", action="store_true")
    a = ap.parse_args()
    prefix = "calibration_" if a.calibration else ""
    df = pd.read_csv(os.path.join(RESULTS, prefix + "raw.csv.gz"))
    cand = candidates()
    cell_list = G.cells()
    res = {q: {c: {"failures": [], "n_na": 0, "failed_cells": 0, "diagnostic_min_step_share": {}} for c in cand[q]} for q in QUESTIONS}
    for cell in cell_list:
        sub = df[(df.arr == cell[0]) & (df["size"] == cell[1]) & (df.marginal == cell[2])]
        M = cell_matrices(sub)
        for q in QUESTIONS:
            ok = [c for c in cand[q] if applicable(c, cell[0])]
            for c in cand[q]:
                if c not in ok:
                    res[q][c]["n_na"] += 1
            fails, diag = evaluate_cell(M, cell[0], q, [NAMES.index(c) for c in ok])
            for j, lst in fails.items():
                r = res[q][NAMES[j]]
                r["diagnostic_min_step_share"][G.cell_name(cell)] = diag[j]
                if lst:
                    r["failed_cells"] += 1
                    r["failures"].append({"cell": G.cell_name(cell), "rules": sorted({x for x, _ in lst}), "first_failure": lst[0][1]})
    excluded = [c for p, c, _ in COLS if (TAXONOMY[p]["aspect"] == "composite" or REG[p].function.__module__.endswith("efficiency"))
                and c.endswith("[0]") and not is_overall_score(c)]
    summary = {"overall_tuples_with_non_score_first_component": excluded, "thresholds": {"DEFINED_MIN": DEFINED_MIN, "REACT_MIN": REACT_MIN, "IGNORE_MAX": IGNORE_MAX},
               "seeds": sorted(int(s) for s in df.seed.unique()), "cells": [G.cell_name(c) for c in cell_list],
               "questions": {}}
    rows = []
    for q in QUESTIONS:
        recs = [{"output": c, **r} for c, r in res[q].items()]
        d = decide(recs, q)
        summary["questions"][q] = {"n_candidates": len(recs), "n_zero_failed_cells": sum(r["failed_cells"] == 0 for r in recs),
                                   **d, "outputs": res[q]}
        rows += [{"question": q, "output": r["output"], "failed_cells": r["failed_cells"], "n_na_cells": r["n_na"]} for r in recs]
    timing = pd.read_csv(os.path.join(RESULTS, prefix + "timing.csv"))
    wall, workers, nseeds = open(os.path.join(RESULTS, prefix + "wall_seconds.txt")).read().split()
    per_cell = timing.groupby("cell").seconds.sum()
    summary["runtime"] = {"wall_seconds": float(wall), "workers": int(workers), "seeds": int(nseeds),
                          "cpu_seconds_per_cell_mean": float(per_cell.mean()),
                          "projected_wall_seconds_40_seeds": float(wall) * 40 / int(nseeds)}
    if a.calibration:
        mb = res["bias"]["MB"]["failures"]
        kt = [f for f in res["pattern"]["KendallTau"]["failures"]
              if "R3 ignores" in f["rules"] and not f["cell"].endswith("-zeros")]
        summary["calibration_checks"] = {"MB_bias_failed_cells": mb, "KendallTau_R3_failed_nonzeros_cells": kt}
    with open(os.path.join(RESULTS, prefix + "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, prefix + "failed_cells_by_output.csv"), index=False)
    for q, v in summary["questions"].items():
        print(f"{q}: {v['n_candidates']} candidates, {v['n_zero_failed_cells']} with 0 failed cells, "
              f"winner={v['winner']} tie={v['tie']} by {v['decided_by']}")
    print(summary["runtime"])


if __name__ == "__main__":
    main()
