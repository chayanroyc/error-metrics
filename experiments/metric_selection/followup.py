"""ADDED AFTER SEEING RESULTS. Follow-up analyses on the EXISTING simulation results.

None of this was in design v2. It was designed after the main results were read, so it is
exploratory. No new simulations: oracle features are computed on pred/obs regenerated
deterministically with the same seeds as run.py:mixture_job.

Facts read from code:
 (a) analyse.recovery() fits on RAW signed metric values (mix is not passed through dist()).
     Only cinkus() and the response table use distance-to-ideal (|value - ideal|).
 (b) tests/test_metric_selection_recipes.py asserts mean/sd preservation on the LOG scale for
     type P (w = log(obs)); outliers keep the raw mean; timing keeps sorted raw values.

Usage: python followup.py
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import kurtosis, skew

import analyse as A
import generate as G
from run import RESULTS

TAG = "[ADDED AFTER SEEING RESULTS]"
NAMES = {"t_offset": "offset", "t_loga": "amplitude", "t_timing": "timing",
         "t_noise": "noise", "t_outliers": "outliers", "t_shape": "shape"}
ORACLE = ["or_lag", "or_kurt_resid", "or_dskew", "or_frac_out"]
SETS = {
    "i  MAEdec+KGEdp+BDSdec": ["MAEdecomposition", "KGEdp", "BDSdecomposition"],
    "ii KGEdp+KendallTau": ["KGEdp", "KendallTau"],
    "iii KGEdp+Kendall+PHI+GMB": ["KGEdp", "KendallTau", "PHI", "GMB"],
    "iv KGEdp alone": ["KGEdp"],
    "v  RMSE alone": ["RMSE"],
    "vi MAE+RMSE+MB+R": ["MAE", "RMSE", "MB", "R"],
}


def oracle_features(pred, obs):
    n = len(obs)
    a, b = pred - pred.mean(), obs - obs.mean()
    nf = 1 << (2 * n - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(a, nf) * np.conj(np.fft.rfft(b, nf)), nf)
    maxlag = n // 2
    lags = np.arange(-maxlag, maxlag + 1)
    lag = lags[np.argmax(cc[lags % nf])]            # >0: pred lags obs
    r = pred - obs
    mad = np.median(np.abs(r - np.median(r)))
    frac = float(np.mean(np.abs(r) > 3 * mad)) if mad > 0 else 0.0
    return {"or_lag": float(lag), "or_kurt_resid": float(kurtosis(r)),
            "or_dskew": float(skew(pred) - skew(obs)), "or_frac_out": frac}


def regen(dt, n, idx):
    rng = np.random.default_rng([idx, n, 0 if dt == "P" else 1, 4])   # same as run.mixture_job
    lv = G.mixture_levels(rng)
    obs = G.base_series(dt, n, 10_000 + idx)
    pred = G.apply_errors(obs, dt, rng, **lv)
    return lv, obs, pred


def oracle_frame(dt, n, mix_ids):
    rows = []
    for i in mix_ids:
        lv, obs, pred = regen(dt, n, int(i))
        rows.append({"mix": int(i), **oracle_features(pred, obs)})
    return pd.DataFrame(rows)


def check_regen(mix):
    """Regenerated truth must equal stored truth (guards the determinism claim)."""
    bad = 0
    for dt in G.DTYPES:
        for n in G.LENGTHS:
            m = mix[(mix.dtype == dt) & (mix.n == n)].set_index("mix")
            for i in (0, 123, 599):
                lv, _, _ = regen(dt, n, i)
                bad += not (np.isclose(m.loc[i, "t_offset"], lv["offset"], rtol=1e-6) and
                            np.isclose(m.loc[i, "t_noise"], lv["noise"], rtol=1e-6) and
                            m.loc[i, "t_timing"] == lv["timing"])
    return bad


def fit_eval(m, cols, dist_mode=False):
    """Same model and split as analyse.recovery (train mix<400, test mix>=400)."""
    m = m.sort_values("mix")
    tr, te = m[m["mix"] < A.N_TRAIN_MIX], m[m["mix"] >= A.N_TRAIN_MIX]
    X, Xt = tr[cols].to_numpy(float), te[cols].to_numpy(float)
    # float32 overflow guard (needed once all 143 columns are used): |x| > 1e30 or inf -> NaN,
    # then the usual median imputation. Applied identically to every set in this file.
    X[~(np.abs(X) < 1e30)] = np.nan
    Xt[~(np.abs(Xt) < 1e30)] = np.nan
    keep = ~np.all(np.isnan(X), axis=0)
    mdl = A._model().fit(X[:, keep], tr[A.FACTORS].to_numpy())
    return dict(zip(A.FACTORS, A.r2(te[A.FACTORS].to_numpy(), mdl.predict(Xt[:, keep]))))


def comps(parents):
    return [c for p in parents for c in A.COMPONENTS[p]]


def job(dt, n, mix):
    m = mix[(mix.dtype == dt) & (mix.n == n)].sort_values("mix").reset_index(drop=True)
    m = m.merge(oracle_frame(dt, n, m["mix"]), on="mix")
    allc = [c for _, c, _ in A.COLS]
    out = {"ceiling_raw": fit_eval(m, allc),
           "ceiling_dist": fit_eval(A.dist(m), allc),
           "oracle_only": fit_eval(m, ORACLE),
           "oracle_plus_all": fit_eval(m, ORACLE + allc)}
    for k, p in SETS.items():
        out["set:" + k] = fit_eval(m, comps(p))
    return (dt, n), out


def main():
    warnings.simplefilter("ignore")
    print(TAG, "exploratory follow-up, not part of design v2")
    if A.SKIPPED:
        print(f"{len(A.SKIPPED)} metrics of the library are not in the saved runs and are skipped:", ", ".join(A.SKIPPED))
    mix = A.read("mixtures.csv.gz")
    cin = A.read("cinkus.csv.gz")
    print("regeneration mismatches (expect 0):", check_regen(mix))
    res = dict(Parallel(n_jobs=-1)(delayed(job)(dt, n, mix) for dt in G.DTYPES for n in G.LENGTHS))
    # table: per dtype, mean over the 3 lengths
    tabs = {}
    for dt in G.DTYPES:
        keys = list(res[(dt, G.LENGTHS[0])])
        rows = {}
        for k in keys:
            v = pd.DataFrame([res[(dt, n)][k] for n in G.LENGTHS]).mean()
            v.index = [NAMES[i] for i in v.index]
            v["MEAN"] = v.mean()
            rows[k] = v
        tabs[dt] = pd.DataFrame(rows).T
    pd.set_option("display.width", 200)
    for dt in G.DTYPES:
        flag = "  <- clean evidence (recipes are exact on the raw scale)" if dt == "A" else \
               "  (recipes preserve mean/sd on the LOG scale only)"
        print(f"\n{TAG} held-out recovery R^2, type {dt}{flag}; mean over n=50,365,3650")
        print(tabs[dt].round(2).to_string())
    print(f"\n{TAG} per-length MEAN R^2")
    for k in ["ceiling_raw", "oracle_only", "oracle_plus_all"]:
        print(k, {f"{dt}/{n}": round(float(np.mean(list(res[(dt, n)][k].values()))), 2)
                  for dt in G.DTYPES for n in G.LENGTHS})
    # Cinkus on candidate sets (as analyse.py defines it: distance-to-ideal, pooled components)
    print(f"\n{TAG} Cinkus test (analyse.cinkus, distance-to-ideal), overall pass / worst pair, mean over n")
    crow = {}
    for k, p in SETS.items():
        o, w, _ = A.cinkus_summary(A.cinkus(cin, p))
        for dt in G.DTYPES:
            crow[(k, dt)] = (float(o.xs(dt).mean()), float(w.xs(dt).min()),
                             {n: round(float(o[(dt, n)]), 3) for n in G.LENGTHS})
    for dt in G.DTYPES:
        print(f"type {dt}")
        for k in SETS:
            ov, wr, per = crow[(k, dt)]
            print(f"  {k:28s} overall {ov:.3f}  worst-pair(min over n) {wr:.3f}  per n {per}")
    with open(os.path.join(RESULTS, "followup_summary.json"), "w") as fh:
        json.dump({"note": TAG, "per_dtype_n": {f"{d}/{n}": v for (d, n), v in res.items()},
                   "cinkus": {f"{k}|{dt}": v[:2] for (k, dt), v in crow.items()}}, fh, indent=1)


if __name__ == "__main__":
    main()
