"""Rules R1 to R3 per (output, question, cell) and the winner per question.

Usage: python analyse.py [--calibration]
Reads results/raw.csv.gz (or calibration_raw.csv.gz), writes results/summary.json and
results/failed_cells_by_output.csv (or the calibration_ versions).
"""
# v3 changes (answering the independent audit):
#  - observed values get a seeded random affine map (scale 10^U(-2,2), centre s*U(-3,3) for normal and heavy);
#  - every damage acts on the RAW values and changes one property exactly (offset: mean; amplitude: SD;
#    shape: skew with mean and SD kept, g capped per pair; local: 10 % of points; unbalanced: 60/40 signs, net
#    +-0.2 M sd; mixed: zero net; shift: one common overlap; noise: fresh draw for every level);
#  - bias also targets local and unbalanced (signed levels, sign checked at every level); error size and overall
#    also target local, mixed and unbalanced;
#  - R1 is checked per (damage, level); R3 is the median of per-seed ratios at EVERY level of each must-ignore
#    damage, fails on NaN and when the target does not move;
#  - spread candidates include every SD-ratio tuple component, verified numerically; INE is included;
#  - outputs equal within 1e-9 relative on every pair form ONE candidate (equivalence class);
#  - summary.json lists passes_by_construction, support violations, g_eff, worst R2 share and worst R3 ratio.
# This test is an elimination screen: a metric that IS the property a question defines passes by algebra.
# The winner order was fixed before any result was read: fewest failed cells, then highest worst-case R2 share.
# ---------------------------------------------------------------------------
# DECISION THRESHOLDS. They are choices, not literature values: 0.99, 0.90 and 0.1 were set by the author.
# ---------------------------------------------------------------------------
DEFINED_MIN = 0.99      # R1: m finite in at least this share of the pairs of every (damage, level) used
REACT_MIN = 0.90        # R2: share of seeds in which d rises at each of the two points (and the bias sign is right)
IGNORE_MAX = 0.1        # R3: median over seeds of |ignore shift| / |target shift| must be at most this
WILSON_Z = 1.96         # Wilson 95 % lower bound is reported next to the R2 share
EQ_RTOL = 1e-9          # outputs equal within this relative tolerance on every pair are one candidate
SD_RATIO_TOL = 1e-9     # |component - std(pred)/std(obs)| below this on 5 random pairs
STEPS = ("fewest failed cells", "highest worst-case R2 share")
# Outputs whose pass follows from their formula (names; a class containing one is listed whole).
# Bias: MB and its observation-SD normalization measure the signed mean change.
# Spread: verified SD ratios (added below), squared SD difference and symmetric SD distance.
# Distribution: no formula guarantees both target reactions across the generated samples.
# Pattern: rank correlations ignore increasing transforms. Noise and lag reactions remain empirical.
# Error size: MAE, max error and quadratic norms grow with these nonzero residuals.
# Relative error size: observation-normalized norms scale with residual magnitude at fixed
# observations and cancel a common units factor when their denominators are defined.
# Gain: forward and reverse regression slopes recover the multiplier or its reciprocal on
# proportional pairs. Centred slopes also ignore offsets, through-origin slopes need not.
# Overall: no construction guarantees reaction to every target.
BY_CONSTRUCTION = {
    "bias": ["MB", "KGEdp[3]"], "spread": ["KSdecomposition[2]", "MSPAEF[4]"],
    "distribution": [], "pattern": ["SpearmanR", "KendallTau", "RNP[1]", "Esp[1]"],
    "error size": ["MAE", "PinballLoss", "ME", "RMSE", "RSE", "MSE", "SSE"],
    "relative error size": ["RAE", "RelSE", "RRSE", "MASE", "iqRMSE", "MSPAEF[2]", "NMAEp", "RMSD", "MAD"],
    "gain": ["SBF", "LME[4]", "LCEf[4]", "LCEf[5]", "INE[3]"], "overall": [],
}
# ---------------------------------------------------------------------------

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

import generate as G
from run import COLS, NO_IDEAL, RESULTS, metric_value, needs_order
from error_metrics import ErrorMetrics, MetricRegistry
from error_metrics._taxonomy import TAXONOMY

PARENT = {c: p for p, c, _ in COLS}
IDEAL = np.array([i for _, _, i in COLS])
NAMES = [c for _, c, _ in COLS]
REG = MetricRegistry.get_all_metrics()

# question -> (target damages, must-ignore damages)
QUESTIONS = {
    "bias": (["offset", "local", "unbalanced"], ["noise", "amplitude", "shape", "mixed"]),
    "spread": (["amplitude"], ["noise", "offset", "shape"]),
    "distribution": (["shape", "amplitude"], ["noise"]),
    "pattern": (["noise", "shift"], ["offset", "amplitude", "shape"]),
    "error size": (["scaling", "offset", "local", "mixed", "unbalanced"], []),
    "relative error size": (["proportional", "local", "mixed"], ["units"]),
    "gain": (["proportional"], ["offset", "units"]),
    "overall": (["offset", "amplitude", "shape", "noise", "shift", "local", "mixed", "unbalanced"], []),
}
SIGNED = ("offset", "local", "unbalanced")  # levels carry the sign of the expected bias


def is_overall_score(col):
    """Scalar output, or component [0] of a tuple whose docstring Returns line names [0] as the metric itself."""
    if "[" not in col:
        return True
    if not col.endswith("[0]"):
        return False
    ret = [l for l in (REG[PARENT[col]].function.__doc__ or "").splitlines() if l.strip().startswith("Returns")]
    return bool(ret) and ret[0].split("(", 1)[-1].split(",")[0].strip() == PARENT[col]


def tuple_components_check(n_pairs=5, seed=0):
    """Numerically sort every tuple component: SD ratio, CV ratio or other.

    A component is an SD ratio when |component - std(pred)/std(obs)| < SD_RATIO_TOL on all random pairs.
    Returns (sd_ratio columns, {column: reason} of the others).
    """
    rng = np.random.default_rng(seed)
    pairs = []
    for i in range(n_pairs):
        o = rng.lognormal(0.0, 0.5, 200)
        pred = np.abs(0.8 * o + rng.normal(0.3, 0.3, 200)) + 0.05
        # Negative association distinguishes a signed SMA slope from an SD ratio.
        pairs.append((pred if i else np.sort(pred)[::-1], o if i else np.sort(o)))
    cols = [c for _, c, _ in COLS if "[" in c]
    sd_ratio, other = [], {}
    vals = {c: [] for c in cols}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p, o in pairs:
            em = ErrorMetrics(p, o)
            for parent in dict.fromkeys(PARENT[c] for c in cols):
                try:
                    v = metric_value(parent, em, o)
                except Exception:
                    v = ()
                for i, x in enumerate(v if isinstance(v, tuple) else ()):
                    if f"{parent}[{i}]" in vals:
                        vals[f"{parent}[{i}]"].append(float(x))
    for c in cols:
        v = np.array(vals[c])
        if len(v) != n_pairs:
            other[c] = "not computable on the random pairs"
            continue
        sd = np.array([p.std() / o.std() for p, o in pairs])
        cv = np.array([(p.std() / p.mean()) / (o.std() / o.mean()) for p, o in pairs])
        if np.all(np.abs(v - sd) < SD_RATIO_TOL):
            sd_ratio.append(c)
        elif np.all(np.abs(v - cv) < SD_RATIO_TOL):
            other[c] = "CV ratio, not an SD ratio"
        else:
            other[c] = "not an SD ratio"
    return sd_ratio, other


# Component meanings follow the Returns and Formula sections of the registered metrics.
BIAS_MAGNITUDE = (
    "MSDdecomposition[1]", "BVdecomposition[1]", "BDSdecomposition[1]", "KSdecomposition[1]",
    "NSEdecomposition[3]", "MSPAEF[3]", "MAEdecomposition[1]",
)
COMPONENTS = {
    "bias": "KGE[3] KGE2012[3] KGEdp[3] DE[3] LME[3] LCEf[3] RNP[3] SMAdecomposition[1] EventScores[0]",
    "spread": "SMAdecomposition[0] KGE2012[2] SPAEF[2] Esp[2] MSPAEF[4] KSdecomposition[2] BVdecomposition[2] INE[0]",
    "distribution": "DE[2] RNP[2] SPAEF[3] WASPAEF[3] BDSdecomposition[2]",
    "pattern": ("KGE[1] KGE2012[1] KGEdp[1] DE[1] LME[1] LCEf[1] RNP[1] MSPAEF[1] "
                "SPAEF[1] Esp[1] Esp[3] WASPAEF[1] INE[4] GTcriteria[0] GTcriteria[3] GTcriteria[4] "
                "NSEdecomposition[1] MSDdecomposition[3] KSdecomposition[3] SMAdecomposition[4] "
                "BDSdecomposition[3] PeakTiming[0] MAEdecomposition[3] MSEsystematic[2] INE[2]"),
    "error size": ("MSDdecomposition[0] SMAdecomposition[2] BVdecomposition[0] BDSdecomposition[0] "
                   "QuantileDecomposition[0] MAEdecomposition[0] MSEsystematic[0] KSdecomposition[0] SMAdecomposition[3] MSEsystematic[1] "
                   "QuantileDecomposition[1] QuantileDecomposition[2] QuantileDecomposition[3] QuantileDecomposition[4]"),
    "relative error size": "MSPAEF[2]",
    "gain": "GTcriteria[1] GTcriteria[2] LME[4] LCEf[4] LCEf[5] INE[3] MSDdecomposition[2] MAEdecomposition[2] NSEdecomposition[2] INE[1]",
    "overall": ("NSEdecomposition[0] EventScores[1] EventScores[2] EventScores[3] EventScores[4] "
                "EventScores[5] EventScores[6] EventScores[7] EventScores[8]"),
}

# Components without a matching target. Each reason names the missing measurement.
OMITTED_COMPONENTS = {
    "No damage grades the fraction of total error attributable to a source.": (
        "SMAdecomposition[5] SMAdecomposition[6] KSdecomposition[4] KSdecomposition[5] KSdecomposition[6]"),
}


def candidates(sd_ratio):
    """Collect scalar metrics by property and assign tuple components individually."""
    groups = {q: COMPONENTS[q].split() for q in QUESTIONS}
    groups["bias"].extend(BIAS_MAGNITUDE)
    groups["spread"].extend(sd_ratio)
    agreement = {"RD", "WIA", "WIAr", "BM", "FoM"}
    for parent, col, _ in COLS:
        aspect = TAXONOMY[parent]["aspect"]
        if (aspect == "composite" or REG[parent].function.__module__.endswith("efficiency")
                or parent in agreement) and is_overall_score(col):
            groups["overall"].append(col)
        if parent != col:
            continue
        if parent == "PCD":
            groups["pattern"].append(col)
        elif aspect == "accuracy" and (parent in {"RelSE", "RRSE"} or col not in groups["overall"]):
            units = TAXONOMY[parent]["properties"]["units"]
            question = {"data": "error size", "squared_data": "error size",
                        "percent": "relative error size", "none": "relative error size"}[units]
            groups[question].append(col)
        elif aspect in {"bias", "spread", "distribution_shape", "association"}:
            question = {"distribution_shape": "distribution", "association": "pattern"}.get(aspect, aspect)
            groups[question].append(col)
    groups["gain"].append("SBF")
    return {q: list(dict.fromkeys(cols)) for q, cols in groups.items()}


def coverage(groups):
    """Account for each output before grouping numerically equivalent candidates."""
    records = {col: {"ideal": ideal, "questions": []} for _, col, ideal in COLS}
    for reason, cols in OMITTED_COMPONENTS.items():
        for col in cols.split():
            records[col]["excluded"] = reason
    for cols in NO_IDEAL.values():
        for col in cols:
            records[col] = {"ideal": None, "questions": [], "excluded": "no fixed ideal"}
    records["PeakTiming[1]"] = {"ideal": None, "questions": [], "excluded": "peak count has no fixed ideal"}
    for question, cols in groups.items():
        for col in cols:
            records[col]["questions"].append(question)
            if question == "bias":
                records[col]["bias_mode"] = "magnitude" if col in BIAS_MAGNITUDE else "signed"
            if needs_order(PARENT[col]):
                records[col]["arrangements"] = ["series"]
    for col, rec in records.items():
        if bool(rec["questions"]) == ("excluded" in rec):
            raise ValueError(f"{col} must have questions or an explicit exclusion")
    return records


def same_values(a, b):
    """Equal within EQ_RTOL relative on every pair; NaN positions must agree."""
    na, nb = np.isnan(a), np.isnan(b)
    if not np.array_equal(na, nb):
        return False
    a, b = a[~na], b[~nb]
    with np.errstate(invalid="ignore"):
        return bool(np.all((a == b) | (np.abs(a - b) <= EQ_RTOL * np.maximum(np.abs(a), np.abs(b)))))


def equivalence_classes(df, cols):
    """Groups of columns that agree on every row (first of each group is its representative)."""
    X = {c: df[c].to_numpy(float) for c in cols}
    sample = np.linspace(0, len(df) - 1, min(len(df), 2000)).astype(int)
    classes = []
    for c in cols:
        for cl in classes:
            r = cl[0]
            if same_values(X[r][sample], X[c][sample]) and same_values(X[r], X[c]):
                cl.append(c)
                break
        else:
            classes.append([c])
    return classes


def applicable(col, arr):
    return not (needs_order(PARENT[col]) and arr != "series")


def chains(damage, arr):
    """[(side, [keys])]: keys run from the neutral pair outward; key = (damage, level)."""
    und = ("undamaged", 0.0)
    if damage in ("proportional", "offset", "amplitude", "shape", "local", "unbalanced"):
        return [(s, [und] + [(damage, float(l)) for l in G.LEVELS[damage][s]]) for s in ("neg", "pos")]
    if damage in ("noise", "mixed"):
        return [("both", [und] + [(damage, float(s)) for s in G.LEVELS[damage]["both"]])]
    if damage == "units":
        return [("both", [("proportional", G.UNITS_BASE_GAIN)] + [("units", c) for c in G.LEVELS["units"]["both"]])]
    if damage == "shift":
        return [("both", [("shift_ref", 0.0)] + [("shift", float(k)) for k in G.LEVELS["shift"]["both"]])] \
            if arr in G.ORDERED else []
    if damage == "scaling":
        return [("both", [("noise", G.SCALING_BASE_NOISE)] + [("scaling", float(c)) for c in G.LEVELS["scaling"]["both"]])]
    raise ValueError(damage)


def base_key(key):
    return ("shift_ref", 0.0) if key[0] == "shift" else ("undamaged", 0.0)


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
    """Failures {col index: [(rule, detail)]}, diagnostic step shares, worst R2 share and worst R3 ratio per output."""
    targets, ignores = QUESTIONS[question]
    tch = [(t, s, k) for t in targets for s, k in chains(t, arr)]
    ich = [(t, s, k) for t in ignores for s, k in chains(t, arr)]
    used = {("undamaged", 0.0)} | {k for _, _, ks in tch + ich for k in ks}
    fails = {j: [] for j in cols_idx}
    diag = {j: {} for j in cols_idx}
    worst = {j: 1.0 for j in cols_idx}
    worst_r3 = {j: 0.0 for j in cols_idx}
    ix = np.array(cols_idx)
    ideal = IDEAL[ix]
    signed_indices = [a for a, j in enumerate(cols_idx) if question == "bias" and NAMES[j] not in BIAS_MAGNITUDE]
    S = M[("undamaged", 0.0)].shape[0]
    # R1: per (damage, level), not pooled
    fin_min = np.ones(len(ix))
    fin_at = [None] * len(ix)
    for k in sorted(used):
        f = np.mean(np.isfinite(M[k][:, ix]), axis=0)
        for a in range(len(ix)):
            if f[a] < fin_min[a]:
                fin_min[a], fin_at[a] = f[a], k
    for a, j in enumerate(cols_idx):
        if fin_min[a] < DEFINED_MIN:
            fails[j].append(("R1 defined", {"finite_share": round(float(fin_min[a]), 4), "at": list(fin_at[a])}))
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
                worst[j] = min(worst[j], float(np.nan_to_num(frac[a], nan=0.0)))
                if frac[a] < REACT_MIN:
                    fails[j].append(("R2 reacts", {"damage": dmg, "side": side, "point": point, "from": lo, "to": hi,
                                                   "share": round(float(frac[a]), 3),
                                                   "wilson_lower": round(float(wilson_lower(frac[a], S)), 3)}))
        if signed_indices and dmg in SIGNED:
            for k in keys[1:]:
                with np.errstate(invalid="ignore"):
                    frac = np.mean(np.sign(M[k][:, ix] - ideal) == np.sign(k[1]), axis=0)
                for a in signed_indices:
                    j = cols_idx[a]
                    worst[j] = min(worst[j], float(np.nan_to_num(frac[a], nan=0.0)))
                    if frac[a] < REACT_MIN:
                        fails[j].append(("R2 reacts (sign)", {"damage": dmg, "level": k[1], "share": round(float(frac[a]), 3),
                                                              "wilson_lower": round(float(wilson_lower(frac[a], S)), 3)}))
    # R3: at every level of every must-ignore damage, median over seeds of |ignore shift| / |target shift|
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for tdmg, tside, tkeys in tch:
            den = np.abs(M[tkeys[-1]][:, ix] - M[base_key(tkeys[-1])][:, ix])
            tg = np.median(den, axis=0)  # NaN in any seed gives NaN: no nan-dropping
            for idmg, iside, ikeys in ich:
                for ik in ikeys[1:]:
                    num = np.abs(M[ik][:, ix] - M[ikeys[0]][:, ix])
                    ratio = num / den
                    ratio[(den == 0) & (num == 0)] = 0.0
                    med = np.median(ratio, axis=0)
                    for a, j in enumerate(cols_idx):
                        ok = bool(tg[a] > 0 and med[a] <= IGNORE_MAX)
                        worst_r3[j] = max(worst_r3[j], float(med[a]) if np.isfinite(med[a]) else np.inf)
                        if not ok:
                            fails[j].append(("R3 ignores", {"ignored": f"{idmg}/{iside}", "level": ik[1],
                                                            "target": f"{tdmg}/{tside}",
                                                            "median_ratio": None if not np.isfinite(med[a]) else float(med[a]),
                                                            "target_median_shift": None if not np.isfinite(tg[a]) else float(tg[a])}))
    return fails, diag, worst, worst_r3


def sort_key(rec):
    return (rec["failed_cells"], -rec["worst_r2_share"])


def decide(records, question):
    ordered = sorted(records, key=sort_key)
    best = sort_key(ordered[0])
    tied = [r["output"] for r in ordered if sort_key(r) == best]
    if len(tied) > 1:
        return {"winner": None, "tie": tied, "decided_by": "TIE on the evidence: the user decides"}
    nxt = sort_key(ordered[1]) if len(ordered) > 1 else None
    step = next((i for i in range(2) if nxt is None or best[i] != nxt[i]), 1)
    return {"winner": ordered[0]["output"], "tie": [], "decided_by": STEPS[step]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", action="store_true")
    a = ap.parse_args()
    prefix = "calibration_" if a.calibration else ""
    df = pd.read_csv(os.path.join(RESULTS, prefix + "raw.csv.gz"))
    sd_ratio, excluded_comp = tuple_components_check()
    cand = candidates(sd_ratio)
    inventory = coverage(cand)
    print(f"Excluded outputs: {sum('excluded' in r for r in inventory.values())}")
    # equivalence classes per question: one candidate named by all members
    classes = {}
    for q, cols in cand.items():
        if q == "bias":
            signed = [c for c in cols if c not in BIAS_MAGNITUDE]
            classes[q] = equivalence_classes(df, signed) + equivalence_classes(df, BIAS_MAGNITUDE)
        else:
            classes[q] = equivalence_classes(df, cols)
    name = lambda cl: " = ".join(cl)
    cell_list = G.cells()
    res = {q: {name(cl): {"members": cl, "failures": [], "n_na": 0, "failed_cells": 0, "worst_r2_share": 1.0,
                          "worst_r3_ratio": 0.0, "diagnostic_min_step_share": {}} for cl in classes[q]} for q in QUESTIONS}
    for cell in cell_list:
        sub = df[(df.arr == cell[0]) & (df["size"] == cell[1]) & (df.marginal == cell[2])]
        M = cell_matrices(sub)
        for q in QUESTIONS:
            ok = [cl for cl in classes[q] if applicable(cl[0], cell[0])]
            for cl in classes[q]:
                if cl not in ok:
                    res[q][name(cl)]["n_na"] += 1
            fails, diag, worst, worst3 = evaluate_cell(M, cell[0], q, [NAMES.index(cl[0]) for cl in ok])
            for cl in ok:
                j = NAMES.index(cl[0])
                r = res[q][name(cl)]
                r["diagnostic_min_step_share"][G.cell_name(cell)] = diag[j]
                r["worst_r2_share"] = min(r["worst_r2_share"], worst[j])
                r["worst_r3_ratio"] = max(r["worst_r3_ratio"], worst3[j])
                if fails[j]:
                    r["failed_cells"] += 1
                    r["failures"].append({"cell": G.cell_name(cell), "rules": sorted({x for x, _ in fails[j]}), "first_failure": fails[j][0][1]})
    for q in QUESTIONS:
        for r in res[q].values():
            r["worst_r3_ratio"] = None if not np.isfinite(r["worst_r3_ratio"]) else r["worst_r3_ratio"]
    pbc = {}
    for q in QUESTIONS:
        base = BY_CONSTRUCTION[q] + (sd_ratio if q == "spread" else [])
        pbc[q] = [name(cl) for cl in classes[q] if any(m in base for m in cl)]
    summary = {"framing": "elimination screen: an output that IS the property a question defines passes by algebra; "
                          "the test shows which OTHER candidates break",
               "thresholds": {"DEFINED_MIN": DEFINED_MIN, "REACT_MIN": REACT_MIN, "IGNORE_MAX": IGNORE_MAX,
                              "note": "choices by the author, not literature values"},
               "seeds": sorted(int(s) for s in df.seed.unique()), "cells": [G.cell_name(c) for c in cell_list],
               "sd_ratio_components": sd_ratio, "other_tuple_components_in_sd_check": excluded_comp, "coverage": inventory,
               "equivalence_classes": {q: [cl for cl in classes[q] if len(cl) > 1] for q in QUESTIONS},
               "passes_by_construction": pbc,
               "outside_support_share": {m: {d: round(float(v), 4) for d, v in g.groupby("damage").outside.mean().items()}
                                         for m, g in df.groupby("marginal")},
               "g_eff_mean": {m: {str(lv): round(float(v), 4) for lv, v in g[g.damage == "shape"].groupby("level").geff.mean().items()}
                              for m, g in df.groupby("marginal")},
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
                          "projected_wall_seconds_500_seeds": float(wall) * 500 / int(nseeds)}
    if a.calibration:
        find = lambda q, n: next((v for k, v in res[q].items() if n in v["members"]), None)
        mb, kt = find("bias", "MB"), find("pattern", "KendallTau")
        summary["calibration_checks"] = {"MB_bias_failed_cells": mb["failures"] if mb else None,
                                         "KendallTau_R3_failed_nonzeros_cells": [f for f in kt["failures"] if "R3 ignores" in f["rules"]
                                                                                 and not f["cell"].endswith("-zeros")] if kt else None}
    with open(os.path.join(RESULTS, prefix + "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, prefix + "failed_cells_by_output.csv"), index=False)
    for q, v in summary["questions"].items():
        print(f"{q}: {v['n_candidates']} candidates, {v['n_zero_failed_cells']} with 0 failed cells, "
              f"winner={v['winner']} tie={v['tie']} by {v['decided_by']}; by construction: {pbc[q]}")
    print(summary["runtime"])


if __name__ == "__main__":
    main()
