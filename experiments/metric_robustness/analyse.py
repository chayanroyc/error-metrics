"""Rules R1 to R3 per (output, question, cell) and the winner per question.

Usage: python analyse.py [--calibration] [--cells-subset old45]
Reads results/raw.csv.gz (or calibration_raw.csv.gz), writes results/summary.json and
results/failed_cells_by_output.csv (or the calibration_ versions). --cells-subset old45 analyses only
the original 45 cells (all but the 1,000-point unordered cells) and writes files with an old45_ infix.

Event questions: EventScores and ClassScores outputs are scored once per (cell, cutoff) unit. A target
chain (one damage, one side) joins a unit only when the damage changes the contingency table in at
least TABLE_CHANGE_MIN of the seeds. Any chain joins only when the median realized event share at its
neutral pair lies within SHARE_RATIO of the intended share. Skipped chains are reported with the reason.
"""
# DECISION THRESHOLDS. They are choices, not literature values: 0.99, 0.90 and 0.1 were set by the author.
# ---------------------------------------------------------------------------
DEFINED_MIN = 0.99      # R1: m finite in at least this share of the pairs of every (damage, level) used
REACT_MIN = 0.90        # R2: share of seeds in which d rises at each of the two points (and the bias sign is right)
TABLE_CHANGE_MIN = 0.90  # event units: share of seeds in which the smallest target level changes the contingency table
SHARE_RATIO = 2.0       # event units: the median realized event share must be within this factor of the intended share
IGNORE_MAX = 0.1        # R3: median over seeds of |ignore shift| / |target shift| must be at most this
WILSON_Z = 1.96         # Wilson 95 % lower bound is reported next to the R2 share
SD_RATIO_TOL = 1e-9     # |component - std(pred)/std(obs)| below this on 5 random pairs
STEPS = ("fewest failed cells", "highest worst-case R2 share", "highest minimum finite share",
         "lowest worst contamination response", "lowest worst near-zero response")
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
    "event frequency": [], "event agreement": [],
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
from run import (compute, COLS, NO_IDEAL, RESULTS, metric_value, needs_order, base_parent, cutoff_column,
                 CUTOFFS, MIN_N, THRESHOLD_VARIANTS, SHARE_COLS, EVENT_PARENTS)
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
    # Event questions run once per cutoff of CUTOFFS. Frequency bias has one entry, so it is listed as the answer.
    "event frequency": (["offset", "local", "unbalanced"], ["noise"]),
    "event agreement": (["offset", "amplitude", "shape", "noise", "shift", "local", "mixed", "unbalanced"], []),
}
EVENT_QUESTIONS = ("event frequency", "event agreement")
# One-sided scores and SEDI are scored under the event agreement chains and reported, never ranked.
REPORTED_ONLY = ("EventScores[1] EventScores[2] EventScores[3] EventScores[8] "
                 "ClassScores[0] ClassScores[1] ClassScores[2] ClassScores[3]").split()
REPORTED_QUESTION = "event agreement"
REPORTED_REASON = ("one-sided scores fail the two-sided reaction rule by construction and SEDI is undefined "
                   "whenever a table cell is 0: scored and reported, never ranked")
SIGNED = ("offset", "local", "unbalanced")  # levels carry the sign of the expected bias
# Frequency bias: unbalanced damage widens both tails (60 % of points up, 40 % down), so FBI can rise on
# both sides and its sign is not the sign of the level. Unbalanced is a target there with the R2 reaction only.
EVENT_SIGNED = ("offset", "local")


def is_overall_score(col):
    """Scalar output, or component [0] of a tuple whose docstring Returns line names [0] as the metric itself."""
    if "[" not in col:
        return True
    if not col.endswith("[0]"):
        return False
    ret = [l for l in (REG[base_parent(PARENT[col])].function.__doc__ or "").splitlines() if l.strip().startswith("Returns")]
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
    cols = [c for p, c, _ in COLS if "[" in c and p not in THRESHOLD_VARIANTS]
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
    "bias": "KGE[3] KGE2012[3] KGEdp[3] DE[3] LME[3] LCEf[3] RNP[3] SMAdecomposition[1]",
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
    "overall": "NSEdecomposition[0]",
    "event frequency": "EventScores[0]",
    # CSI, ETS, HSS, PSS, then ACC, F1, F2, MCC, MK, BA
    "event agreement": ("EventScores[4] EventScores[5] EventScores[6] EventScores[7] "
                        "ClassScores[4] ClassScores[5] ClassScores[6] ClassScores[7] ClassScores[8] ClassScores[9]"),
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
        if parent in THRESHOLD_VARIANTS or parent in EVENT_PARENTS:
            continue  # cutoff variants are data of the event units; event outputs are listed in COMPONENTS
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
    records = {col: {"ideal": ideal, "questions": []} for p, col, ideal in COLS if p not in THRESHOLD_VARIANTS}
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
            if question == "event frequency":
                records[col]["bias_mode"] = "signed for offset and local damage, direction flips for cutoffs below"
            if question in EVENT_QUESTIONS:
                records[col]["cutoffs"] = list(CUTOFFS)
            if needs_order(PARENT[col]):
                records[col]["arrangements"] = ["series"]
    for col in REPORTED_ONLY:
        records[col].update(reported_only=REPORTED_REASON, scored_under=REPORTED_QUESTION, cutoffs=list(CUTOFFS))
    for col, rec in records.items():
        if (bool(rec["questions"]) + ("excluded" in rec) + ("reported_only" in rec)) != 1:
            raise ValueError(f"{col} must have questions or an explicit exclusion")
    return records


# Formula families on their common domain. The key supplies a common response
# scale so taking a square root or multiplying by 100 cannot win a tie.
FAMILIES = {
    "MB": "KGEdp[3]",
    "BVdecomposition[1]": "MSDdecomposition[1] BDSdecomposition[1] KSdecomposition[1] NSEdecomposition[3] MSPAEF[3]",
    "KGE[2]": "KGEdp[2] LME[2] LCEf[2] WASPAEF[2] INE[5]",
    "SBF": "LME[4] LCEf[4] INE[3]",
    "MAE": "MAEdecomposition[0] MAGE CRPS PinballLoss",
    "MSE": ("MSDdecomposition[0] SMAdecomposition[2] BVdecomposition[0] BDSdecomposition[0] "
            "QuantileDecomposition[0] MSEsystematic[0] KSdecomposition[0] RMSE SSE RSE"),
    "RelSE": "RRSE NSE EC SS NNSE NSEdecomposition[0]",
    "iqRMSE": "MSPAEF[2]",
    "NMAEp": "MAD",
    "RE": "MNAE MAPE",
    "SpearmanR": "RNP[1] Esp[1]",
    "R": "KGE[1] KGE2012[1] KGEdp[1] DE[1] LME[1] LCEf[1] SPAEF[1] WASPAEF[1] INE[4] MSPAEF[1]",
    "R2": "GTcriteria[0] NSEdecomposition[1]",
    "KGE[3]": "KGE2012[3] LME[3] LCEf[3] RNP[3]",
    "KGE2012[2]": "SPAEF[2] Esp[2]",
    "EV": "VAF",
    "RAE": "LCE",
    "A20": "AIndex",
    "GMAE": "GRMSE",
    # Event scores: PSS = 2 BA - 1, F1 = 2 CSI / (1 + CSI), ETS = HSS / (2 - HSS), TNR = 1 - POFD, FOR = 1 - NPV.
    "EventScores[7]": "ClassScores[9]",
    "EventScores[4]": "ClassScores[5]",
    "EventScores[6]": "EventScores[5]",
    "EventScores[3]": "ClassScores[0]",
    "ClassScores[1]": "ClassScores[2]",
}
FAMILY = {member: ref for ref, others in FAMILIES.items() for member in [ref, *others.split()]}

def event_transforms(raw):
    """Event-score members of FAMILIES as a function of their reference output (raw: output -> value)."""
    return {"ClassScores[9]": (raw["EventScores[7]"] + 1) / 2,
            "ClassScores[5]": 2 * raw["EventScores[4]"] / (1 + raw["EventScores[4]"]),
            "EventScores[5]": raw["EventScores[6]"] / (2 - raw["EventScores[6]"]),
            "ClassScores[0]": 1 - raw["EventScores[3]"],
            "ClassScores[2]": 1 - raw["ClassScores[1]"]}


def check_formula_families():
    """Verify declared transforms on finite synthetic pairs before using a family."""
    rng = np.random.default_rng(109)
    checked = set()
    for n, mean, slope in [(10, -2, -1), (30, 4, 0.8), (50, 4, -0.6)]:
        obs = rng.normal(mean, 0.6, n)
        pred = 4 + slope * (obs - mean) + rng.normal(0, 0.5, n)
        raw = compute(pred, obs, "series")
        mse, mb = raw["MSE"], raw["MB"]
        expected = {
            "KGEdp[3]": mb / obs.std(), "NSEdecomposition[3]": (mb / obs.std())**2,
            "MSPAEF[3]": abs(mb) / np.subtract(*np.percentile(obs, [75, 25])),
            "PinballLoss": raw["MAE"] / 2, "RMSE": np.sqrt(mse), "SSE": n * mse,
            "RSE": np.sqrt(n * mse / (n - 2)), "MAD": np.sign(obs.mean()) * 100 * raw["NMAEp"],
            "RRSE": np.sqrt(raw["RelSE"]), "NNSE": 1 / (1 + raw["RelSE"]),
            "LCE": 1 - raw["RAE"], "VAF": 100 * raw["EV"], "MAPE": 100 * raw["RE"],
        }
        expected.update(dict.fromkeys(("NSE", "EC", "SS", "NSEdecomposition[0]"), 1 - raw["RelSE"]))
        expected.update(event_transforms(raw))
        for col, ref in FAMILY.items():
            value = expected.get(col, raw[ref])
            if np.isfinite(value) and np.isfinite(raw[col]):
                if not np.isclose(raw[col], value, rtol=1e-9, atol=1e-12):
                    raise ValueError(f"formula mismatch for {col} in {ref} family")
                checked.add(col)
    if FAMILY.keys() - checked:
        raise ValueError(f"no shared finite example for {sorted(FAMILY.keys() - checked)}")


STRESS_KEYS = ([("good", 0.)] + [(k, v) for k, levels in G.STRESS_LEVELS.items() for v in levels]
               + [(side, v) for side in ("outlier_obs", "outlier_pred") for v in G.OUTLIER_SHARES])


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


def wilson_lower(p, n):
    return (p + WILSON_Z ** 2 / (2 * n) - WILSON_Z * np.sqrt(p * (1 - p) / n + WILSON_Z ** 2 / (4 * n * n))) \
        / (1 + WILSON_Z ** 2 / n)


def cell_matrices(df):
    """(damage, level) -> seeds x outputs array, seeds sorted."""
    out = {}
    nseeds = df.seed.nunique()
    if df.duplicated(["damage", "level", "seed"]).any():
        raise ValueError("duplicate seed within a damage level")
    for (dmg, lv), g in df.groupby(["damage", "level"]):
        if len(g) != nseeds:
            raise ValueError(f"incomplete seed set for {dmg} {lv}")
        out[(dmg, float(lv))] = g.sort_values("seed")[NAMES].to_numpy(float)
    return out


def question_chains(arr, question):
    """(target chains, must-ignore chains) of a question, each a list of (damage, side, keys)."""
    targets, ignores = QUESTIONS[question]
    return ([(t, s, k) for t in targets for s, k in chains(t, arr)],
            [(t, s, k) for t in ignores for s, k in chains(t, arr)])


def evaluate_cell(M, arr, question, cols_idx, tch=None, ich=None, direction="above",
                  defined_min=None, react_min=None, ignore_max=None):
    """Failures {col index: [(rule, detail)]}, diagnostic step shares, worst R2 share and worst R3 ratio per output.

    tch and ich replace the chains of the question (event units pass the chains that survived screening).
    direction is the event direction: for "below" a positive offset gives fewer events, so the sign of
    frequency bias flips. defined_min, react_min and ignore_max replace DEFINED_MIN, REACT_MIN and
    IGNORE_MAX for this call (None keeps the module constant).
    """
    defined_min = DEFINED_MIN if defined_min is None else defined_min
    react_min = REACT_MIN if react_min is None else react_min
    ignore_max = IGNORE_MAX if ignore_max is None else ignore_max
    if tch is None or ich is None:
        default_t, default_i = question_chains(arr, question)
        tch = default_t if tch is None else tch
        ich = default_i if ich is None else ich
    flip = -1.0 if direction == "below" else 1.0
    used = {("undamaged", 0.0)} | {k for _, _, ks in tch + ich for k in ks}
    fails = {j: [] for j in cols_idx}
    diag = {j: {} for j in cols_idx}
    worst = {j: 1.0 for j in cols_idx}
    worst_r3 = {j: 0.0 for j in cols_idx}
    ix = np.array(cols_idx)
    ideal = IDEAL[ix]
    signed_indices = [a for a, j in enumerate(cols_idx)
                      if (question == "bias" and NAMES[j] not in BIAS_MAGNITUDE) or question == "event frequency"]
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
        if fin_min[a] < defined_min:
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
                if frac[a] < react_min:
                    fails[j].append(("R2 reacts", {"damage": dmg, "side": side, "point": point, "from": lo, "to": hi,
                                                   "share": round(float(frac[a]), 3),
                                                   "wilson_lower": round(float(wilson_lower(frac[a], S)), 3)}))
        if signed_indices and dmg in (EVENT_SIGNED if question == "event frequency" else SIGNED):
            for k in keys[1:]:
                with np.errstate(invalid="ignore"):
                    frac = np.mean(np.sign(M[k][:, ix] - ideal) == flip * np.sign(k[1]), axis=0)
                for a in signed_indices:
                    j = cols_idx[a]
                    worst[j] = min(worst[j], float(np.nan_to_num(frac[a], nan=0.0)))
                    if frac[a] < react_min:
                        fails[j].append(("R2 reacts (sign)", {"damage": dmg, "level": k[1], "share": round(float(frac[a]), 3),
                                                              "wilson_lower": round(float(wilson_lower(frac[a], S)), 3)}))
    # R3: at every level of every must-ignore damage, median over seeds of |ignore shift| / |target shift|
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for tdmg, tside, tkeys in tch:
            base_key = ("shift_ref", 0.) if tdmg == "shift" else ("undamaged", 0.)
            den = np.abs(M[tkeys[-1]][:, ix] - M[base_key][:, ix])
            tg = np.median(den, axis=0)  # NaN in any seed gives NaN: no nan-dropping
            for idmg, iside, ikeys in ich:
                for ik in ikeys[1:]:
                    num = np.abs(M[ik][:, ix] - M[ikeys[0]][:, ix])
                    ratio = num / den
                    ratio[(den == 0) & (num == 0)] = 0.0
                    med = np.median(ratio, axis=0)
                    for a, j in enumerate(cols_idx):
                        ok = bool(tg[a] > 0 and med[a] <= ignore_max)
                        worst_r3[j] = max(worst_r3[j], float(med[a]) if np.isfinite(med[a]) else np.inf)
                        if not ok:
                            fails[j].append(("R3 ignores", {"ignored": f"{idmg}/{iside}", "level": ik[1],
                                                            "target": f"{tdmg}/{tside}",
                                                            "median_ratio": None if not np.isfinite(med[a]) else float(med[a]),
                                                            "target_median_shift": None if not np.isfinite(tg[a]) else float(tg[a])}))
    return fails, diag, worst, worst_r3


def stress_evidence(M, cell, question, cols, tag=None, tch=None, ich=None):
    """Measure movement in percentile points on the same physical target grid.

    tag selects the event cutoff of the columns and of the family reference; tch and ich are the chains
    of the unit (default: the chains of the question).
    """
    if tch is None or ich is None:
        default_t, default_i = question_chains(cell[0], question)
        tch = default_t if tch is None else tch
        ich = default_i if ich is None else ich
    used = {k for _, _, keys in tch + ich for k in keys}
    native = [NAMES.index(cutoff_column(c, tag)) for c in cols]
    ref = [NAMES.index(cutoff_column(FAMILY.get(c, c), tag)) for c in cols]
    unrestricted = cell[2] in ("normal", "heavy")
    scoring = used | (set(STRESS_KEYS) - {("constant", 1), ("small", 2)} if unrestricted else set())
    finite = np.min([np.isfinite(M[k][:, native]).mean(axis=0) for k in scoring], axis=0)
    grid = sorted({k for _, _, keys in tch for k in keys})

    def percentile(key):
        value = M[key][:, ref]
        valid = np.isfinite(value)
        rank = np.zeros_like(value)
        for k in grid:
            cut = M[k][:, ref]
            valid &= np.isfinite(cut)
            rank += (cut < value) + 0.5 * (cut == value)
        return np.where(valid, rank / len(grid), np.nan)

    def movement(keys, baseline):
        start = percentile(baseline)
        shifts = [np.median(np.abs(percentile(k) - start), axis=0) for k in keys]
        maximum = np.max(shifts, axis=0)
        return np.where(np.isfinite(maximum), maximum, np.inf)

    spikes = [(side, lv) for side in ("outlier_obs", "outlier_pred") for lv in G.OUTLIER_SHARES]
    return finite, movement(spikes, ("good", 0)), movement([("mean_sd", lv) for lv in (-1e-8, 0., 1e-8)], ("mean_sd", 1.))


def sort_key(rec):
    def loss(field):
        value = rec[field]
        return np.inf if value is None else round(value, 6)
    return (rec["failed_cells"], -rec["worst_r2_share"], -rec["finite_share"],
            loss("outlier_rank_shift"), loss("near_zero_rank_shift"))


def decide(records, question):
    groups = {}
    dropped = {}
    for rec in records:
        col = rec["output"]
        if rec["n_na"]:
            dropped[col] = f"series-only output, inapplicable in {rec['n_na']} cells"
        else:
            groups.setdefault(FAMILY.get(col, col), []).append(rec)
    result = {"winner": None, "tie": [], "dropped_outputs": dropped}
    if not groups:
        return {**result, "decided_by": "no eligible outputs"}
    scores = {family: min(map(sort_key, members)) for family, members in groups.items()}
    best = min(scores.values())
    choices = sorted(" / ".join(sorted(r["output"] for r in groups[f])) for f in groups if scores[f] == best)
    if len(choices) > 1:
        return {**result, "tie": choices, "decided_by": "TIE on the evidence: the user decides"}
    rivals = [score for score in scores.values() if score != best]
    reason = "one information family"
    if rivals:
        step = next(i for i, pair in enumerate(zip(best, min(rivals))) if pair[0] != pair[1])
        reason = STEPS[step]
    return {**result, "winner": choices[0], "decided_by": reason}


def share_matrices(df):
    """(damage, level) -> seeds x len(SHARE_COLS) array of realized event shares, seeds sorted."""
    return {(dmg, float(lv)): g.sort_values("seed")[SHARE_COLS].to_numpy(float) for (dmg, lv), g in df.groupby(["damage", "level"])}


NEW_CELL = ("unordered", 1000)  # the cells added with the rare-event cutoffs; old45 leaves them out


def cell_points(cell):
    return int(np.prod(G.shape_of(cell[0], cell[1])))


def unit_tags(cell):
    """Cutoffs scored in a cell. Rare-event cutoffs need a large sample and are absent, not undefined, in small cells."""
    n = cell_points(cell)
    return [tag for tag in CUTOFFS if n >= MIN_N.get(tag, 0)]


def screen_chains(M, shares, arr, question, tag):
    """Chains of an event (cell, cutoff) unit that count, and the skipped ones with the reason.

    A chain is skipped when the median over seeds of the realized event share at its neutral pair is
    strictly more than SHARE_RATIO times or strictly less than 1 / SHARE_RATIO times the intended share.
    A target chain is also skipped when its smallest level changes the contingency table (ACC below 1)
    in fewer than TABLE_CHANGE_MIN of the seeds; chains start at a perfect pair.
    """
    intended = CUTOFFS[tag][2]
    share_col = SHARE_COLS.index(f"share@{tag}")
    acc = NAMES.index(cutoff_column("ClassScores[4]", tag))
    tch, ich = question_chains(arr, question)
    kept = {"target": [], "ignore": []}
    skipped = []
    for role, chs in (("target", tch), ("ignore", ich)):
        for dmg, side, keys in chs:
            median = float(np.median(shares[keys[0]][:, share_col]))
            reason = value = None
            if not np.isfinite(median):
                reason, value = "realized share undefined", None
            elif median > SHARE_RATIO * intended or median < intended / SHARE_RATIO:
                reason, value = "realized share outside 0.5x to 2x of intended", median
            elif role == "target":
                with np.errstate(invalid="ignore"):
                    changed = float(np.mean(M[keys[1]][:, acc] < 1))
                if changed < TABLE_CHANGE_MIN:
                    reason, value = "table changed in under 90 % of seeds", changed
            if reason:
                skipped.append({"role": role, "damage": dmg, "side": side, "reason": reason, "value": value})
            else:
                kept[role].append((dmg, side, keys))
    return kept["target"], kept["ignore"], skipped


def share_summary(values):
    """Median, min and max of realized shares; None where every value is NaN."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return {"median": round(float(np.median(v)), 4), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}


def raw_cells(path, chunksize=2048):
    """Read the contiguous cell blocks emitted by run.py, including chunk boundaries."""
    keys = ["arr", "size", "marginal"]
    current, pieces = None, []
    with pd.read_csv(path, usecols=keys + ["seed", "damage", "level", "outside", "geff"] + NAMES + SHARE_COLS,
                     chunksize=chunksize) as reader:
        for chunk in reader:
            for cell, part in chunk.groupby(keys, sort=False):
                if pieces and current != cell:
                    yield current, pd.concat(pieces, ignore_index=True)
                    pieces.clear()
                pieces.append(part)
                current = cell
        if pieces:
            yield current, pd.concat(pieces, ignore_index=True)


def new_results(scored):
    """Empty per-question, per-output records. Event questions also count units: n_units counts units and
    failed_cells counts failed units."""
    return {q: {col: {"members": [col], "failures": [], "n_na": 0, "failed_cells": 0, "worst_r2_share": 1.,
                      "worst_r3_ratio": 0., "finite_share": 1., "outlier_rank_shift": 0., "near_zero_rank_shift": 0.,
                      "restricted_probe_rank_shifts": {},
                      "diagnostic_min_step_share": {}, "probe_finite_share": {},
                      **({"n_units": 0} if q in EVENT_QUESTIONS else {})} for col in cols} for q, cols in scored.items()}


def score_cell(res, cell, M, shares, scored, skipped_units, unit_counts, thresholds=None):
    """Score every output of one cell under every question and add the evidence to res.

    M and shares are the seeds x outputs matrices of the cell. skipped_units and unit_counts collect the
    event units. thresholds is a dict with any of defined_min, react_min and ignore_max (see evaluate_cell).
    """
    thresholds = thresholds or {}
    name = G.cell_name(cell)
    if set(STRESS_KEYS) - M.keys():
        raise ValueError("missing robustness probes: regenerate raw output with the current recipes")
    for q, cols in scored.items():
        ok = [c for c in cols if applicable(c, cell[0])]
        for c in set(cols) - set(ok):
            res[q][c]["n_na"] += 1
        if not ok:
            continue
        for tag in (unit_tags(cell) if q in EVENT_QUESTIONS else [None]):
            tch = ich = None
            direction = "above"
            if tag is not None:
                tch, ich, skipped = screen_chains(M, shares, cell[0], q, tag)
                skipped_units += [{"question": q, "cell": name, "cutoff": tag, **x} for x in skipped]
                if not tch:
                    skipped_units.append({"question": q, "cell": name, "cutoff": tag, "role": "unit", "damage": None,
                                          "side": None, "reason": "no target chain left", "value": None})
                    continue
                direction = CUTOFFS[tag][1]
                unit_counts[q][tag] = unit_counts[q].get(tag, 0) + 1
            label = name if tag is None else f"{name}@{tag}"
            indices = [NAMES.index(cutoff_column(c, tag)) for c in ok]
            probe_finite = {k: np.isfinite(M[k][:, indices]).mean(axis=0) for k in STRESS_KEYS}
            finite, influence, near_zero = stress_evidence(M, cell, q, ok, tag, tch, ich)
            fails, diag, worst, worst3 = evaluate_cell(M, cell[0], q, indices, tch, ich, direction, **thresholds)
            for pos, (c, j) in enumerate(zip(ok, indices)):
                r = res[q][c]
                if tag is not None:
                    r["n_units"] += 1
                for (probe, level), share in probe_finite.items():
                    key = f"{probe}/{level}"
                    r["probe_finite_share"][key] = min(r["probe_finite_share"].get(key, 1.), share[pos])
                r["finite_share"] = min(r["finite_share"], finite[pos])
                for field, value in (("outlier_rank_shift", influence[pos]), ("near_zero_rank_shift", near_zero[pos])):
                    if cell[2] in ("normal", "heavy"):
                        r[field] = max(r[field], value)
                    else:
                        report = r["restricted_probe_rank_shifts"].setdefault(label, {})
                        report[field] = float(value) if np.isfinite(value) else None
                r["diagnostic_min_step_share"][label] = diag[j]
                r["worst_r2_share"] = min(r["worst_r2_share"], worst[j])
                r["worst_r3_ratio"] = max(r["worst_r3_ratio"], worst3[j])
                if fails[j]:
                    r["failed_cells"] += 1
                    r["failures"].append({"cell": name, **({"cutoff": tag} if tag else {}),
                                          "rules": sorted({x for x, _ in fails[j]}), "first_failure": fails[j][0][1]})


def finish_results(res):
    """Take the reported-only outputs out of the ranking and turn non-finite evidence into None. Returns the reported-only records."""
    reported = {c: res[REPORTED_QUESTION].pop(c) for c in REPORTED_ONLY}
    for record in [r for records in res.values() for r in records.values()] + list(reported.values()):
        for field in ("worst_r3_ratio", "outlier_rank_shift", "near_zero_rank_shift"):
            if not np.isfinite(record[field]):
                record[field] = None
    return reported


def decisions(res):
    """Question -> decide() result for the records of res (call finish_results first)."""
    return {q: decide([{"output": c, **r} for c, r in res[q].items()], q) for q in QUESTIONS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", action="store_true")
    ap.add_argument("--cells-subset", choices=["old45"],
                    help="analyse only the original 45 cells; outputs get an old45_ infix")
    a = ap.parse_args()
    prefix = "calibration_" if a.calibration else ""
    out_prefix = prefix + ("old45_" if a.cells_subset else "")
    seeds = None
    allowed = set(G.CALIBRATION_SEEDS if a.calibration else range(1000, 1500))
    check_formula_families()
    sd_ratio, excluded_comp = tuple_components_check()
    cand = candidates(sd_ratio)
    inventory = coverage(cand)
    print(f"Excluded outputs: {sum('excluded' in r for r in inventory.values())}")
    all_cells = G.cells()
    cell_list = [c for c in all_cells if not (a.cells_subset == "old45" and c[:2] == NEW_CELL)]
    classes = {}
    for q, cols in cand.items():
        families = {}
        for col in cols:
            families.setdefault(FAMILY.get(col, col), []).append(col)
        classes[q] = list(families.values())
    scored = {q: cols + (REPORTED_ONLY if q == REPORTED_QUESTION else []) for q, cols in cand.items()}
    # Event outputs are scored once per (cell, cutoff) unit, so n_units counts units and failed_cells counts failed units.
    res = new_results(scored)
    outside_stats, shape_stats, seen = [], [], set()
    skipped_units, unit_counts, share_report = [], {q: {} for q in EVENT_QUESTIONS}, {}
    for cell, sub in raw_cells(os.path.join(RESULTS, prefix + "raw.csv.gz")):
        if cell in seen or cell not in all_cells:
            raise ValueError(f"unexpected or repeated cell {cell}")
        if cell not in cell_list:
            continue
        seen.add(cell)
        cell_seeds = set(sub.seed.unique())
        if seeds is None:
            seeds = cell_seeds
            if not seeds <= allowed or (a.calibration and seeds != allowed):
                raise ValueError("unexpected seeds for this analysis")
        if cell_seeds != seeds:
            raise ValueError(f"incomplete seed set in {cell}")
        outside_stats.append(sub.groupby(["marginal", "damage"]).outside.agg(["sum", "count"]))
        shape_stats.append(sub[sub.damage == "shape"].groupby(["marginal", "level"]).geff.agg(["sum", "count"]))
        M = cell_matrices(sub)
        shares = share_matrices(sub)
        name = G.cell_name(cell)
        share_report[name] = {tag: share_summary(sub.loc[sub.damage == "undamaged", f"share@{tag}"]) for tag in unit_tags(cell)}
        del sub
        score_cell(res, cell, M, shares, scored, skipped_units, unit_counts)
        del M
    if seen != set(cell_list):
        raise ValueError("incomplete raw cell set")
    reported = finish_results(res)

    def means(parts):
        totals = pd.concat(parts).groupby(level=[0, 1]).sum()
        result = {}
        for (marginal, key), value in (totals["sum"] / totals["count"]).items():
            result.setdefault(marginal, {})[str(key)] = round(value, 4)
        return result

    pbc = {}
    for q in QUESTIONS:
        base = BY_CONSTRUCTION[q] + (sd_ratio if q == "spread" else [])
        pbc[q] = [c for c in cand[q] if c in base]
    summary = {"framing": "elimination screen: an output that IS the property a question defines passes by algebra; "
                          "the test shows which OTHER candidates break",
               "thresholds": {"DEFINED_MIN": DEFINED_MIN, "REACT_MIN": REACT_MIN, "IGNORE_MAX": IGNORE_MAX,
                              "note": "choices by the author, not literature values"},
               "seeds": sorted(int(s) for s in seeds), "cells": [G.cell_name(c) for c in cell_list],
               "sd_ratio_components": sd_ratio, "other_tuple_components_in_sd_check": excluded_comp, "coverage": inventory,
               "equivalence_classes": {q: [cl for cl in classes[q] if len(cl) > 1] for q in QUESTIONS},
               "passes_by_construction": pbc,
               "outside_support_share": means(outside_stats), "g_eff_mean": means(shape_stats),
               "questions": {}}
    by_reason = {q: {} for q in EVENT_QUESTIONS}
    for x in skipped_units:
        by_reason[x["question"]][x["reason"]] = by_reason[x["question"]].get(x["reason"], 0) + 1
    summary["event_cutoffs"] = {
        "cutoffs": {tag: {"quantile": qt, "direction": d, "intended_share": sh, "min_cell_points": MIN_N.get(tag, 0)}
                    for tag, (qt, d, sh) in CUTOFFS.items()},
        "rules": {"TABLE_CHANGE_MIN": TABLE_CHANGE_MIN, "SHARE_RATIO": SHARE_RATIO,
                  "note": "a chain is a (damage, side); skipped chains are reported, not counted"},
        "cells_evaluated_by_cutoff": unit_counts, "skipped_by_reason": by_reason,
        "skipped": skipped_units, "realized_share_undamaged": share_report}
    summary["reported_only"] = {"reason": REPORTED_REASON, "scored_under": REPORTED_QUESTION, "outputs": reported}
    rows = []
    decided = decisions(res)
    for q in QUESTIONS:
        recs = [{"output": c, **r} for c, r in res[q].items()]
        d = decided[q]
        summary["questions"][q] = {"n_candidates": len(recs), "n_zero_failed_cells": sum(r["failed_cells"] == 0 for r in recs),
                                   **d, "outputs": res[q]}
        rows += [{"question": q, "output": r["output"], "failed_cells": r["failed_cells"], "n_na_cells": r["n_na"]} for r in recs]
    rows += [{"question": "reported only", "output": c, "failed_cells": r["failed_cells"], "n_na_cells": r["n_na"]}
             for c, r in reported.items()]
    summary["core_set"] = {q: v["winner"] for q, v in summary["questions"].items()
                           if v["winner"] and all(res[q][c]["failed_cells"] == 0 and res[q][c]["finite_share"] >= DEFINED_MIN
                                                  for c in v["winner"].split(" / "))}
    timing = pd.read_csv(os.path.join(RESULTS, prefix + "timing.csv"))
    if a.cells_subset:
        timing = timing[timing.cell.isin([G.cell_name(c) for c in cell_list])]
    with open(os.path.join(RESULTS, prefix + "wall_seconds.txt")) as f:
        wall, workers, nseeds = f.read().split()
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
    with open(os.path.join(RESULTS, out_prefix + "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, out_prefix + "failed_cells_by_output.csv"), index=False)
    for q, v in summary["questions"].items():
        print(f"{q}: {v['n_candidates']} candidates, {v['n_zero_failed_cells']} with 0 failed cells, "
              f"winner={v['winner']} tie={v['tie']} by {v['decided_by']}; by construction: {pbc[q]}")
    for q in EVENT_QUESTIONS:
        print(f"{q}: cells evaluated by cutoff {unit_counts[q]}; skipped chains by reason {by_reason[q]}")
    print("reported only (scored under event agreement, never ranked):")
    for c, r in reported.items():
        print(f"  {c}: {r['failed_cells']} failed of {r['n_units']} units, worst R2 share {r['worst_r2_share']:.3f}")
    print(summary["runtime"])


if __name__ == "__main__":
    main()
