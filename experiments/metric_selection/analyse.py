"""Analyses A to E of the metric-selection experiment (design v2).

Run after run.py:  python analyse.py
"""
# ---------------------------------------------------------------------------
# DECISION THRESHOLDS. Fixed before any results were inspected. Do not tune.
# ---------------------------------------------------------------------------
EFFECT_MIN = 3.0          # effect size needed to call a metric "responding"
RHO_MIN = 0.8             # Spearman of distance-to-ideal against |level|
STEP_LIKE = {"A10", "A20", "AIndex", "FAC2", "FoM", "PCD"}  # judged by effect size only
EFFECT_CAP = 1000.0       # effect sizes are capped here (zero spread)
SPREAD_FLOOR_FRAC = 1e-3  # spread is floored at this fraction of the numerator
N_MAJORITY = 2            # a response counts if seen at >= 2 of the 3 lengths
NAN_MAX = 0.05            # "defined" = NaN rate below this
CLUSTER_CUT = 0.3         # cut the dendrogram where 1 - Spearman = 0.3
RECOVERY_R2_MIN = 0.5     # a set "recovers" a factor if held-out R^2 >= this
CINKUS_OVERALL_MIN = 0.9  # bad-bad ranked worse than bad-good in >= 90 % of pairs
CINKUS_PAIR_MIN = 0.8     # and in >= 80 % for every ordered property pair
# Supplementary step (not in design v2, labelled as such in the report):
FWD_MIN_GAIN = 0.02       # forward selection stops when mean R^2 gains less
FWD_MAX_SIZE = 10
N_TRAIN_MIX = 400         # mixtures 0..399 select, 400.. validate
# ---------------------------------------------------------------------------

import json
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline

import generate as G
from run import metric_columns, RESULTS

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.abspath(os.path.join(HERE, "..", "..", "docs", "figures"))


def saved_columns():
    """(columns, skipped): the metric columns of the saved runs, in their order, and the library's metrics they lack.

    The library can have newer metrics than the runs. Without saved runs, every metric of the library is used.
    """
    cols = metric_columns()
    path = os.path.join(RESULTS, "single.csv.gz")
    if not os.path.exists(path):
        return cols, []
    known = {c: (p, c, i) for p, c, i in cols}
    saved = pd.read_csv(path, nrows=0).columns
    kept = [known[c] for c in saved if c in known]
    parents = {p for p, _, _ in kept}
    return kept, list(dict.fromkeys(p for p, _, _ in cols if p not in parents))


COLS, SKIPPED = saved_columns()
PARENT = {c: p for p, c, _ in COLS}
IDEAL = {c: i for _, c, i in COLS}
PARENTS = list(dict.fromkeys(p for p, _, _ in COLS))
COMPONENTS = {p: [c for q, c, _ in COLS if q == p] for p in PARENTS}
FACTORS = ["t_offset", "t_loga", "t_timing", "t_noise", "t_outliers", "t_shape"]
SIDES = {"offset": ["neg", "pos"], "amplitude": ["neg", "pos"], "shape": ["neg", "pos"],
         "timing": ["both"], "noise": ["both"], "outliers": ["both"]}


def read(name):
    return pd.read_csv(os.path.join(RESULTS, name))


def dist(df):
    out = df.copy()
    for c, i in IDEAL.items():
        out[c] = (df[c] - i).abs()
    return out


# ---------------------------------------------------------------- Analysis A
def response_table(single):
    d = dist(single)
    rows = []
    for (dt, n, err), g in d.groupby(["dtype", "n", "error"]):
        for side in SIDES[err]:
            sub = g[g["side"].isin(["zero", side])]
            mag = sub["level"].map(lambda v: G.level_magnitude(err, v)).to_numpy()
            top = mag.max()
            for c in IDEAL:
                v = sub[c].to_numpy()
                at_top, at_zero = v[mag == top], v[mag == 0]
                fin_top = np.isfinite(at_top)
                if fin_top.mean() < 0.5 or np.isfinite(at_zero).sum() == 0:
                    rows.append((dt, n, err, side, c, np.nan, np.nan, False, 1 - fin_top.mean()))
                    continue
                num = np.nanmedian(at_top) - np.nanmedian(at_zero)
                sds = []
                for m in np.unique(mag):
                    x = v[mag == m]
                    x = x[np.isfinite(x)]
                    if len(x) > 3:
                        q75, q25 = np.percentile(x, [75, 25])
                        sds.append((q75 - q25) / 1.349)
                spread = max(np.mean(sds), SPREAD_FLOOR_FRAC * abs(num), 1e-300)
                eff = min(num / spread, EFFECT_CAP) if num != 0 else 0.0
                ok = np.isfinite(v)
                rho = spearmanr(mag[ok], v[ok])[0] if np.ptp(v[ok]) > 0 else 0.0
                rho = 0.0 if not np.isfinite(rho) else rho
                resp = eff >= EFFECT_MIN and (rho > RHO_MIN or PARENT[c] in STEP_LIKE)
                rows.append((dt, n, err, side, c, eff, rho, bool(resp), 1 - ok.mean()))
    return pd.DataFrame(rows, columns=["dtype", "n", "error", "side", "column", "effect", "rho",
                                       "responds", "nan_frac"])


def parent_scores(resp):
    r = resp.copy()
    r["parent"] = r["column"].map(PARENT)
    r["score"] = np.where(r["responds"], np.log1p(r["effect"].clip(upper=EFFECT_CAP)), 0.0)
    ps = r.groupby(["parent", "dtype", "n", "error", "side"]).agg(
        score=("score", "max"), responds=("responds", "any")).reset_index()
    return ps


def profiles(ps):
    """Parent x (dtype, error, side) matrix: median over n of the response score."""
    p = ps.groupby(["parent", "dtype", "error", "side"])["score"].median().unstack(["dtype", "error", "side"])
    return p.fillna(0.0)


def coverage(ps):
    """cover[parent][(dtype, error)] = responds on every side at >= N_MAJORITY lengths."""
    cnt = ps.groupby(["parent", "dtype", "error", "side"])["responds"].sum().reset_index()
    ok = cnt.assign(ok=cnt["responds"] >= N_MAJORITY)
    cov = ok.groupby(["parent", "dtype", "error"])["ok"].all()
    out = {p: set() for p in PARENTS}
    for (p, dt, e), v in cov.items():
        if v:
            out[p].add((dt, e))
    return out


# ---------------------------------------------------------------- Analysis B
def cluster(prof):
    active = prof.index[(prof.abs().sum(axis=1) > 0)]
    X = prof.loc[active].to_numpy()
    k = len(active)
    rho = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            if np.ptp(X[i]) == 0 or np.ptp(X[j]) == 0:
                r = 1.0 if np.array_equal(X[i], X[j]) else 0.0
            else:
                r = spearmanr(X[i], X[j])[0]
            rho[i, j] = rho[j, i] = r if np.isfinite(r) else 0.0
    D = np.clip(1 - rho, 0, 2)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), "average")
    lab = fcluster(Z, CLUSTER_CUT, criterion="distance")
    return list(active), Z, pd.Series(lab, index=active), D


def pc1_check(mix, clusters):
    """Secondary check: remove the overall-badness factor (PC1) from mixtures, recluster."""
    out = {}
    for dt in G.DTYPES:
        m = dist(mix[(mix["dtype"] == dt) & (mix["n"] == 365)])
        par = [p for p in clusters.index if m[COMPONENTS[p]].isna().mean().mean() < NAN_MAX]
        M = np.column_stack([m[COMPONENTS[p]].rank(pct=True).fillna(0.5).mean(axis=1) for p in par])
        M = (M - M.mean(0)) / (M.std(0) + 1e-12)
        u, s, vt = np.linalg.svd(M, full_matrices=False)
        share = s[0] ** 2 / (s ** 2).sum()
        R = M - np.outer(u[:, 0] * s[0], vt[0])
        C = np.corrcoef(R.T)
        D = np.clip(1 - C, 0, 2)
        np.fill_diagonal(D, 0)
        lab = fcluster(linkage(squareform(D, checks=False), "average"), CLUSTER_CUT, "distance")
        a = clusters.loc[par].to_numpy()
        # fraction of same-cluster pairs (primary) that are also same-cluster after PC1 removal
        same_a = a[:, None] == a[None, :]
        same_b = lab[:, None] == lab[None, :]
        iu = np.triu_indices(len(par), 1)
        out[dt] = {"pc1_share": float(share), "n_clusters_after": int(lab.max()),
                   "pairs_same_cluster_primary": int(same_a[iu].sum()),
                   "of_which_still_same_after_pc1": int((same_a & same_b)[iu].sum())}
    return out


# ---------------------------------------------------------------- Analysis C
def greedy_cover(cov, clusters, nan_rate, universe):
    chosen, covered, used = [], set(), set()
    while covered != universe:
        best, key = None, None
        for p, s in cov.items():
            if p in chosen or (p in clusters.index and clusters[p] in used):
                continue
            gain = len((s & universe) - covered)
            if gain == 0:
                continue
            both = all(nan_rate[p].get(dt, 1) < NAN_MAX for dt in G.DTYPES)
            k = (gain, both, -sum(nan_rate[p].values()), p)
            if key is None or k[:3] > key[:3] or (k[:3] == key[:3] and p < key[3]):
                best, key = p, k
        if best is None:
            break
        chosen.append(best)
        covered |= cov[best] & universe
        if best in clusters.index:
            used.add(clusters[best])
    return chosen, universe - covered


# ---------------------------------------------------------------- Analysis D
def _features(df, parents):
    return df[[c for p in parents for c in COMPONENTS[p]]].to_numpy(float)


def _model():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         ExtraTreesRegressor(n_estimators=100, min_samples_leaf=2, random_state=0))


def r2(y, p):
    ss = ((y - y.mean(0)) ** 2).sum(0)
    return 1 - ((y - p) ** 2).sum(0) / np.where(ss > 0, ss, np.nan)


def recovery(mix, parents, dtype, n):
    """Held-out R^2 per factor for one set of parents (train on 0..399, test on the rest)."""
    m = mix[(mix["dtype"] == dtype) & (mix["n"] == n)].sort_values("mix")
    tr, te = m[m["mix"] < N_TRAIN_MIX], m[m["mix"] >= N_TRAIN_MIX]
    X, Xt = _features(tr, parents), _features(te, parents)
    keep = ~np.all(np.isnan(X), axis=0)
    if not keep.any():
        return dict.fromkeys(FACTORS, np.nan)
    mdl = _model().fit(X[:, keep], tr[FACTORS].to_numpy())
    return dict(zip(FACTORS, r2(te[FACTORS].to_numpy(), mdl.predict(Xt[:, keep]))))


def _cv_score(mix, parents, keys):
    s = []
    for dt, n in keys:
        m = mix[(mix["dtype"] == dt) & (mix["n"] == n) & (mix["mix"] < N_TRAIN_MIX)]
        X, Y = _features(m, parents), m[FACTORS].to_numpy()
        keep = ~np.all(np.isnan(X), axis=0)
        if not keep.any():
            return -1.0
        X = X[:, keep]
        pred = np.zeros_like(Y)
        for a, b in KFold(3, shuffle=True, random_state=0).split(X):
            pred[b] = _model().fit(X[a], Y[a]).predict(X[b])
        s.append(np.nanmean(r2(Y, pred)))
    return float(np.mean(s))


def forward_select(mix, candidates, keys):
    chosen, cur, hist = [], 0.0, []
    while len(chosen) < FWD_MAX_SIZE:
        scores = Parallel(n_jobs=-1)(delayed(_cv_score)(mix, chosen + [c], keys)
                                     for c in candidates if c not in chosen)
        rest = [c for c in candidates if c not in chosen]
        i = int(np.argmax(scores))
        if scores[i] - cur < FWD_MIN_GAIN:
            break
        chosen.append(rest[i])
        cur = scores[i]
        hist.append((rest[i], cur))
    return chosen, hist


def cinkus(cin, parents):
    """Pass rate of 'bad-bad scores worse than bad-good' for a set of parents."""
    d = dist(cin)
    rows = []
    for (dt, n), g in d.groupby(["dtype", "n"]):
        score = 0.0
        comps = [(p, c) for p in parents for c in COMPONENTS[p]]
        sc = {}
        for p in parents:
            s = []
            for c in COMPONENTS[p]:
                q = np.nanpercentile(g[c], 95) if g[c].notna().any() else np.nan
                if np.isfinite(q) and q > 0:
                    s.append(g[c] / q)
            sc[p] = pd.concat(s, axis=1).mean(axis=1) if s else pd.Series(np.nan, index=g.index)
        g = g.assign(score=pd.concat(sc.values(), axis=1).mean(axis=1))
        single = g[g["second"] == "none"].set_index(["seed", "first"])["score"]
        for _, r in g[g["second"] != "none"].iterrows():
            for good in (r["first"], r["second"]):
                other = r["second"] if good == r["first"] else r["first"]
                rows.append((dt, n, good, other, r["score"] > single[(r["seed"], good)]
                             if np.isfinite(r["score"]) and np.isfinite(single[(r["seed"], good)]) else np.nan))
    df = pd.DataFrame(rows, columns=["dtype", "n", "good_error", "added_error", "pass"])
    df["pass"] = df["pass"].astype(float)
    return df


def cinkus_summary(df):
    pairs = df.groupby(["dtype", "n", "good_error", "added_error"])["pass"].mean()
    overall = df.groupby(["dtype", "n"])["pass"].mean()
    worst = pairs.groupby(["dtype", "n"]).min()
    return overall, worst, pairs


# ---------------------------------------------------------------- plots
INK, GRID, BLUE = "#1a1a1a", "#d9d9d9", "#1b64be"
UNDEFINED = "#bdbdbd"


def plots(prof, active, Z, labels, ps, single):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from matplotlib.patches import Patch
    from scipy.cluster.hierarchy import dendrogram
    plt.rcParams.update({"font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#6aabf1", "#1b64be", "#0e3d7e"])
    order = leaves_list(Z)
    names = [active[i] for i in order]
    # heatmap: min over sides, per (error, dtype)
    cols = [(e, dt) for e in G.ERRORS for dt in G.DTYPES]
    M = np.zeros((len(names), len(cols)))
    nan_share = np.zeros_like(M)  # share of runs where the metric is NaN, mean over its components
    for j, (e, dt) in enumerate(cols):
        sides = [prof[(dt, e, s)] for s in SIDES[e]]
        M[:, j] = pd.concat(sides, axis=1).loc[names].min(axis=1).to_numpy()
        runs = single[(single["dtype"] == dt) & (single["error"] == e)]
        nan_share[:, j] = [runs[COMPONENTS[p]].isna().mean().mean() for p in names]
    undefined = (M == 0) & (nan_share >= NAN_MAX)
    fig, ax = plt.subplots(figsize=(9.0, 0.2 * len(names) + 2.8), layout="constrained")
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=max(M.max(), 1))
    ax.imshow(np.ma.masked_where(~undefined, np.ones_like(M)), aspect="auto", cmap=ListedColormap([UNDEFINED]))
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{e}\n{dt}" for e, dt in cols], fontsize=8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7.5)
    for j in range(1, len(G.ERRORS)):
        ax.axvline(2 * j - 0.5, color="white", lw=2)
    ax.tick_params(axis="x", top=True, labeltop=True, bottom=True, labelbottom=True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, location="top", fraction=0.012, aspect=45, pad=0.012)
    cb.set_label("response strength  log(1 + effect size), 0 = no response", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.legend(handles=[Patch(facecolor="white", edgecolor=INK, lw=0.6, label="no response"),
                       Patch(facecolor=UNDEFINED, label="no response, and undefined (NaN) in "
                             f"{nan_share[undefined].min():.0%} to {nan_share[undefined].max():.0%} of the runs")],
              loc="upper center", bbox_to_anchor=(0.5, -0.018), ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Which metrics respond to which error (P = positive data, A = anomaly data)\n"
                 "weaker side shown; rows follow the dendrogram order", fontsize=9)
    fig.savefig(os.path.join(FIG, "metric-selection-heatmap.png"), dpi=200)
    plt.close(fig)
    # dendrogram
    fig, ax = plt.subplots(figsize=(7.2, 0.2 * len(active) + 1.2))
    dendrogram(Z, labels=active, orientation="left", color_threshold=0, above_threshold_color=BLUE,
               leaf_font_size=7.5, ax=ax)
    ax.axvline(CLUSTER_CUT, color=INK, ls="--", lw=1)
    ax.text(CLUSTER_CUT, 1.005, f" cut at {CLUSTER_CUT}", transform=ax.get_xaxis_transform(),
            fontsize=7.5, va="bottom")
    ax.set_xlabel("distance = 1 - Spearman correlation of response profiles (average linkage)", fontsize=8)
    ax.grid(axis="x", color=GRID, lw=0.5)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "metric-selection-dendrogram.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    warnings.simplefilter("ignore")
    os.makedirs(FIG, exist_ok=True)
    if SKIPPED:
        print(f"{len(SKIPPED)} metrics of the library are not in the saved runs and are skipped:", ", ".join(SKIPPED))
    single, cin, mix = read("single.csv.gz"), read("cinkus.csv.gz"), read("mixtures.csv.gz")
    S = {}
    nan_rate = {p: {dt: float(single[single["dtype"] == dt][COMPONENTS[p]].isna().mean().mean())
                    for dt in G.DTYPES} for p in PARENTS}
    S["nan_rate"] = nan_rate

    resp = response_table(single)
    resp.to_csv(os.path.join(RESULTS, "response_components.csv"), index=False)
    ps = parent_scores(resp)
    prof = profiles(ps)
    prof.to_csv(os.path.join(RESULTS, "response_profiles.csv"))
    cov = coverage(ps)
    silent = [p for p in PARENTS if prof.loc[p].abs().sum() == 0]
    S["silent"] = silent
    S["coverage"] = {p: sorted(f"{e}/{dt}" for dt, e in s) for p, s in cov.items()}

    active, Z, labels, D = cluster(prof)
    S["clusters"] = {int(k): sorted(labels.index[labels == k]) for k in sorted(labels.unique())}
    S["pc1_check"] = pc1_check(mix, labels)
    plots(prof, active, Z, labels, ps, single)

    universe = {(dt, e) for dt in G.DTYPES for e in G.ERRORS}
    chosen, missing = greedy_cover(cov, labels, nan_rate, universe)
    S["cover_set"] = chosen
    S["cover_uncovered"] = sorted(f"{e}/{dt}" for dt, e in missing)
    S["cover_by_member"] = {p: sorted(f"{e}/{dt}" for dt, e in cov[p]) for p in chosen}

    # D(i) recovery for the design-exact set and the baselines
    def rec_table(parents):
        return {f"{dt}/{n}": recovery(mix, parents, dt, n) for dt in G.DTYPES for n in G.LENGTHS}
    S["cover_set_recovery"] = rec_table(chosen)
    cinkus_cache = {}

    def cink(parents, key):
        df = cinkus(cin, parents)
        o, w, pr = cinkus_summary(df)
        cinkus_cache[key] = pr
        return {"overall": {f"{a}/{b}": float(v) for (a, b), v in o.items()},
                "worst_pair": {f"{a}/{b}": float(v) for (a, b), v in w.items()}}
    S["cover_set_cinkus"] = cink(chosen, "cover")

    # Supplementary (not in design v2): forward selection on recovery
    cands = [p for p in PARENTS if all(
        mix[(mix["dtype"] == dt)][COMPONENTS[p]].isna().mean().mean() < NAN_MAX for dt in G.DTYPES)]
    S["fwd_candidates"] = cands
    keys_all = [(dt, n) for dt in G.DTYPES for n in G.LENGTHS]
    fwd, hist = forward_select(mix, cands, keys_all)
    S["fwd_set"], S["fwd_history"] = fwd, hist
    S["fwd_set_recovery"] = rec_table(fwd)
    S["fwd_set_cinkus"] = cink(fwd, "fwd")
    S["fwd_clusters"] = {p: int(labels[p]) if p in labels.index else None for p in fwd}

    # Baselines for context
    S["baseline_recovery"] = {b: rec_table([b]) for b in ("RMSE", "KGE", "NSE", "MAE")
                              if b in PARENTS}
    S["baseline_cinkus"] = {b: cink([b], b) for b in ("RMSE", "KGE", "NSE", "MAE") if b in PARENTS}
    singles = {}
    for p in PARENTS:
        o, _, _ = cinkus_summary(cinkus(cin, [p]))
        singles[p] = float(o.mean())
    S["cinkus_single_metric_overall"] = singles

    # E: stability of picks
    stab = {"cover": {}, "forward": {}}
    for dt in G.DTYPES:
        for n in G.LENGTHS:
            # single length: use the plain per-length response flag
            sub = ps[(ps["dtype"] == dt) & (ps["n"] == n)]
            okk = sub.groupby(["parent", "error"])["responds"].all()
            cn = {p: set() for p in PARENTS}
            for (p, e), v in okk.items():
                if v:
                    cn[p].add((dt, e))
            ch, miss = greedy_cover(cn, labels, nan_rate, {(dt, e) for e in G.ERRORS})
            stab["cover"][f"{dt}/{n}"] = {"set": ch, "uncovered": sorted(e for _, e in miss)}
            f, _ = forward_select(mix, cands, [(dt, n)])
            stab["forward"][f"{dt}/{n}"] = f
    S["stability"] = stab

    with open(os.path.join(RESULTS, "summary.json"), "w") as fh:
        json.dump(S, fh, indent=1, default=str)
    pd.DataFrame({"parent": list(S["cinkus_single_metric_overall"]),
                  "cinkus_pass": list(S["cinkus_single_metric_overall"].values())}).to_csv(
        os.path.join(RESULTS, "cinkus_single_metrics.csv"), index=False)
    print("cover set:", chosen, "uncovered:", S["cover_uncovered"])
    print("forward set:", fwd, hist)


if __name__ == "__main__":
    main()
