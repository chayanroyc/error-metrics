"""Run the spatial_behaviour experiment and apply the pass rules.

Pass rules are the constants and rule functions below. G1 and G2 were set after a scratch run on a few Gomez cells; the Karpasitis rules were set before any Karpasitis run. Run from this folder:  python run.py
Writes results/raw.csv (not in git), results/summary.json and figures in docs/figures/.
"""

import csv
import itertools
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from generate import gomez_pair, karpasitis_pair  # noqa: E402
from error_metrics import ErrorMetrics  # noqa: E402

warnings.simplefilter("error")

# ---- Pass rules (fixed before running) ----------------------------------------------------------
BAND_MARGIN = 0.05        # G1, G2, G2-diag: reading must lie in [5th pct - 0.05, 95th pct + 0.05] of the 100 seeds
BAND_PCT = (5, 95)
PLATEAU_FRAC = 0.02       # near-plateau: (max - min over lam in {0.7, 1.0, 1.3}) < 0.02 * value at lam = 1
LESS_SENSITIVE_FRAC = 0.5  # "less bias-sensitive": mean over rho of [v(delta=3) - v(delta=0)] at lam = 1 < 0.5 * MSPAEF's
# Gomez arm:  G1 = SPAEF (library) vs Fig 2, 60 cells.  G2 = WASPAEF (library) vs Fig 4 (expected to fail).
#             G2-diag = figure-matching reading vs Fig 4 (diagnostic, not a pass rule).
# Karpasitis arm (K-* rules): defined in the functions rules_karpasitis() below.
#   min at 1: argmin over the lam grid == 1.0; above 1: argmin > 1.0; below 1: argmin < 1.0.
#   decreases with rho: at lam = 1 values strictly decrease over rho -0.9, -0.3, 0.3, 0.9.
#   bias-sensitive: at lam = 1, value(delta=3) > value(delta=1) > value(delta=0) for every rho.
# -------------------------------------------------------------------------------------------------

RHOS = [-0.9, -0.3, 0.3, 0.9]
G_LAMS, G_DELTAS, G_KINDS, G_REPS = [0.1, 0.7, 1.0, 1.3, 1.9], [0, 1, 5], ["normal", "disturbed"], 100
K_LAMS, K_DELTAS, K_KINDS, K_REPS = [0.3, 0.5, 0.7, 1.0, 1.3, 1.5, 1.8], [0, 1, 3], ["normal", "skewed"], 200
METRICS = ["MSPAEF", "SPAEF", "Esp", "WASPAEF"]
GOMEZ_METRICS = METRICS + ["WASPAEF_figure_reading"]
FIGDIR = HERE.parents[1] / "docs" / "figures"

warn_counts = {"gomez": {}, "karpasitis": {}}


def safe(arm, name, fn):
    """Call a library method; a warning is counted and gives NaN instead of stopping the run."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return fn()
    except Warning as w:
        key = f"{name}: {type(w).__name__}: {str(w)[:80]}"
        warn_counts[arm][key] = warn_counts[arm].get(key, 0) + 1
        return (float("nan"),) * 4


def library_scores(arm, x, y):
    em = ErrorMetrics(y, x)  # predictions first
    return {
        "MSPAEF": 1.0 - safe(arm, "MSPAEF", em.modified_spatial_efficiency)[0],
        "SPAEF": 1.0 - safe(arm, "SPAEF", em.spatial_efficiency)[0],
        "Esp": 1.0 - safe(arm, "Esp", em.spatial_pattern_efficiency)[0],
        "WASPAEF": safe(arm, "WASPAEF", em.wasserstein_spatial_efficiency)[0],
    }


def waspaef_figure_reading(x, y):
    """Reading reproduced from Gomez et al. Fig. 4, NOT the library: same formula, but phi compares the
    standardized values re-centred on each series' own mean, so a mean gap shows up in phi."""
    r = np.corrcoef(x, y)[0, 1]
    c = y.std() / x.std()
    a = (x - x.mean()) / x.std() + x.mean()
    b = (y - y.mean()) / y.std() + y.mean()
    phi = np.sqrt(np.mean((np.sort(a) - np.sort(b)) ** 2))
    return float(np.sqrt((r - 1) ** 2 + (c - 1) ** 2 + phi**2))


def pct(v):
    v = np.asarray(v, float)
    return [float(np.nanmedian(v)), *[float(p) for p in np.nanpercentile(v, BAND_PCT)]]


def run_arm(arm, rhos, lams, deltas, kinds, reps, pair, offset, metrics, diag):
    rows, stats = [], {}
    cell_id = 0
    for kind, delta, rho, lam in itertools.product(kinds, deltas, rhos, lams):
        vals = {m: [] for m in metrics}
        for rep in range(reps):
            rng = np.random.default_rng([offset + cell_id, rep])
            x, y = pair(rng, rho, lam, delta, kind in ("disturbed", "skewed"))
            s = library_scores(arm, x, y)
            if diag:
                s["WASPAEF_figure_reading"] = waspaef_figure_reading(x, y)
            for m in metrics:
                vals[m].append(s[m])
            rows.append(dict(arm=arm, kind=kind, delta=delta, rho=rho, lam=lam, rep=rep, **{m: s[m] for m in metrics}))
        for m in metrics:
            med, p5, p95 = pct(vals[m])
            stats[(kind, m, rho, delta, lam)] = dict(median=med, p5=p5, p95=p95, seed0=float(vals[m][0]))
        cell_id += 1
    return rows, stats


def band_check(readings, stats, metric, key):
    """Reading vs the [p5 - margin, p95 + margin] band of one metric, normal series. Returns count, largest miss, cells."""
    cells, passed, largest = [], 0, 0.0
    for delta, rho_d in readings[key].items():
        for rho, vals in rho_d.items():
            for lam, rd in zip(readings["lam"], vals):
                s = stats[("normal", metric, float(rho), int(delta), lam)]
                lo, hi = s["p5"] - BAND_MARGIN, s["p95"] + BAND_MARGIN
                miss = max(lo - rd, rd - hi, 0.0)
                ok = miss == 0.0
                passed += ok
                largest = max(largest, miss)
                cells.append(dict(delta=int(delta), rho=float(rho), lam=lam, reading=rd, median=s["median"], seed0=s["seed0"], lo=lo, hi=hi, miss=miss, ok=bool(ok)))
    return dict(passed_cells=passed, total_cells=len(cells), largest_miss=largest, passed=passed == len(cells), cells=cells)


# ---- Karpasitis rules ---------------------------------------------------------------------------
def rules_karpasitis(st):
    med = lambda kind, m, rho, d, lam: st[(kind, m, rho, d, lam)]["median"]  # noqa: E731

    def argmin(kind, m, rho, d):
        return min(K_LAMS, key=lambda lam: med(kind, m, rho, d, lam))

    def plateau(kind, m, rho, d):
        v = [med(kind, m, rho, d, lam) for lam in (0.7, 1.0, 1.3)]
        return (max(v) - min(v)) < PLATEAU_FRAC * med(kind, m, rho, d, 1.0)

    def min_at_1(kind, m, rho, d, allow_plateau=False):
        a = argmin(kind, m, rho, d)
        ok = a == 1.0 or (allow_plateau and plateau(kind, m, rho, d))
        return (f"{kind} {m} rho={rho} delta={d}: argmin={a}" + (f", plateau={bool(plateau(kind, m, rho, d))}" if allow_plateau else ""), bool(ok))

    def above(kind, m, rho, d):
        a = argmin(kind, m, rho, d)
        return (f"{kind} {m} rho={rho} delta={d}: argmin={a}", a > 1.0)

    def below(kind, m, rho, d):
        a = argmin(kind, m, rho, d)
        return (f"{kind} {m} rho={rho} delta={d}: argmin={a}", a < 1.0)

    def decreasing(kind, m, d):
        v = [med(kind, m, rho, d, 1.0) for rho in RHOS]
        return (f"{kind} {m} delta={d}: lam=1 over rho {RHOS} = {[round(x, 4) for x in v]}", all(a > b for a, b in zip(v, v[1:])))

    def bias_sens(kind, m):
        out = []
        for rho in RHOS:
            v = [med(kind, m, rho, d, 1.0) for d in (0, 1, 3)]
            out.append((f"{kind} {m} rho={rho}: lam=1 delta 0,1,3 = {[round(x, 4) for x in v]}", v[2] > v[1] > v[0]))
        return out

    def swing(kind, m):
        return float(np.mean([med(kind, m, rho, 3, 1.0) - med(kind, m, rho, 0, 1.0) for rho in RHOS]))

    def less_sens(kind, m):
        a, b = swing(kind, m), swing(kind, "MSPAEF")
        return (f"{kind} {m} mean delta3-delta0 swing at lam=1 = {a:.4f} vs MSPAEF {b:.4f} (limit {LESS_SENSITIVE_FRAC * b:.4f})", a < LESS_SENSITIVE_FRAC * b)

    R = {}
    def add(rid, label, checks):
        R[rid] = dict(label=label, passed=all(ok for _, ok in checks), checks=[dict(detail=d, ok=bool(ok)) for d, ok in checks])

    rep = "reproduction (same formula as the authors' code)"
    lib = "library definition, qualitative only (bins differ from the authors' code)"
    wlib = "library definition differs from the authors' WSPAEF, qualitative only"
    add("K-M1", f"MSPAEF min at 1 or near-plateau, normal and skewed, every rho and delta [{rep}]", [min_at_1(k, "MSPAEF", r, d, True) for k in K_KINDS for d in K_DELTAS for r in RHOS])
    add("K-M2", f"MSPAEF bias-sensitive, normal and skewed [{rep}]", bias_sens("normal", "MSPAEF") + bias_sens("skewed", "MSPAEF"))
    add("K-M3", f"MSPAEF decreases with rho, normal, every delta [{rep}]", [decreasing("normal", "MSPAEF", d) for d in K_DELTAS])
    add("K-S1", f"SPAEF normal delta=0 min at 1 every rho [{lib}]", [min_at_1("normal", "SPAEF", r, 0) for r in RHOS])
    add("K-S2", f"SPAEF normal delta=3 rho=0.9 above 1 [{lib}]", [above("normal", "SPAEF", 0.9, 3)])
    add("K-S3", f"SPAEF skewed delta in {{1,3}} rho=0.9 above 1 [{lib}]", [above("skewed", "SPAEF", 0.9, d) for d in (1, 3)])
    add("K-S4", f"SPAEF decreases with rho, normal delta=0 [{lib}]", [decreasing("normal", "SPAEF", 0)])
    add("K-S5", f"SPAEF less bias-sensitive than MSPAEF, normal [{lib}]", [less_sens("normal", "SPAEF")])
    add("K-E1", f"Esp normal delta=0 min at 1 every rho [{lib}]", [min_at_1("normal", "Esp", r, 0) for r in RHOS])
    add("K-E2", f"Esp normal delta=3 rho=0.9 above 1 [{lib}]", [above("normal", "Esp", 0.9, 3)])
    add("K-E3", f"Esp skewed delta=1 rho=0.9 above 1; skewed delta=3 above 1 every rho [{lib}]", [above("skewed", "Esp", 0.9, 1)] + [above("skewed", "Esp", r, 3) for r in RHOS])
    add("K-E4", f"Esp decreases with rho, normal delta=0 [{lib}]", [decreasing("normal", "Esp", 0)])
    add("K-E5", f"Esp less bias-sensitive than MSPAEF, normal [{lib}]", [less_sens("normal", "Esp")])
    add("K-W1", f"WASPAEF normal min at 1 every rho and delta [{wlib}]", [min_at_1("normal", "WASPAEF", r, d) for d in K_DELTAS for r in RHOS])
    add("K-W2", f"WASPAEF skewed delta=3 below 1 every rho [{wlib}]", [below("skewed", "WASPAEF", r, 3) for r in RHOS])
    add("K-W3", f"WASPAEF bias-sensitive, normal [{wlib}]", bias_sens("normal", "WASPAEF"))
    add("K-W4", f"WASPAEF decreases with rho, normal delta=0 [{wlib}]", [decreasing("normal", "WASPAEF", 0)])
    return R


# ---- Figures ------------------------------------------------------------------------------------
def grid_fig(stats, metric, kinds, lams, deltas, title, path, readings=None, extra=None):
    fig, axes = plt.subplots(len(deltas), len(RHOS), figsize=(11, 2.6 * len(deltas) + 0.9), sharex=True, squeeze=False)
    colors = {kinds[0]: "#1f77b4", kinds[1]: "#d95f02"}
    for i, d in enumerate(deltas):
        for j, rho in enumerate(RHOS):
            ax = axes[i][j]
            for kind in kinds:
                med = [stats[(kind, metric, rho, d, lam)]["median"] for lam in lams]
                lo = [stats[(kind, metric, rho, d, lam)]["p5"] for lam in lams]
                hi = [stats[(kind, metric, rho, d, lam)]["p95"] for lam in lams]
                ax.fill_between(lams, lo, hi, color=colors[kind], alpha=0.2, lw=0)
                ax.plot(lams, med, "-o", ms=3, color=colors[kind], label=f"{metric} {kind}")
            if extra:
                em = [stats[("normal", extra, rho, d, lam)]["median"] for lam in lams]
                ax.plot(lams, em, "--s", ms=3, color="#7570b3", label=f"{extra} (normal)")
            if readings is not None:
                ax.plot(readings["lam"], readings[d][str(rho)], "k^", ms=5, label="paper reading")
            ax.axvline(1.0, color="0.7", lw=0.8, zorder=0)
            if i == 0:
                ax.set_title(f"rho = {rho}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"delta = {d}\n(lower is better)", fontsize=9)
            if i == len(deltas) - 1:
                ax.set_xlabel("lambda (std ratio)", fontsize=9)
            ax.tick_params(labelsize=8)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    t0 = time.time()
    readings = json.loads((HERE / "paper_readings.json").read_text())

    g_rows, gs = run_arm("gomez", RHOS, G_LAMS, G_DELTAS, G_KINDS, G_REPS, gomez_pair, 0, GOMEZ_METRICS, True)
    k_rows, ks = run_arm("karpasitis", RHOS, K_LAMS, K_DELTAS, K_KINDS, K_REPS, karpasitis_pair, 10_000, METRICS, False)

    g1 = band_check(readings, gs, "SPAEF", "fig2_spaef")
    g2 = band_check(readings, gs, "WASPAEF", "fig4_waspaef")
    g2d = band_check(readings, gs, "WASPAEF_figure_reading", "fig4_waspaef")
    krules = rules_karpasitis(ks)

    (HERE / "results").mkdir(exist_ok=True)
    with open(HERE / "results" / "raw.csv", "w", newline="") as f:
        cols = ["arm", "kind", "delta", "rho", "lam", "rep"] + GOMEZ_METRICS
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(g_rows + k_rows)

    def brief(g):
        return {k: v for k, v in g.items() if k != "cells"}

    summary = dict(
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        constants=dict(BAND_MARGIN=BAND_MARGIN, BAND_PCT=list(BAND_PCT), PLATEAU_FRAC=PLATEAU_FRAC, LESS_SENSITIVE_FRAC=LESS_SENSITIVE_FRAC),
        library_warnings=warn_counts,
        note="Scores are distances (lower is better, 0 perfect): 1 - score for MSPAEF, SPAEF, Esp; WASPAEF as returned. WASPAEF_figure_reading is a reading reproduced from Gomez et al. Fig. 4, not the library.",
        gomez_rules=dict(
            G1=dict(label="SPAEF (library) vs Fig 2, normal series; reproduction", **brief(g1)),
            G2=dict(label="WASPAEF (library) vs Fig 4, normal series; reproduction, expected to fail", **brief(g2)),
            G2_diag=dict(label="WASPAEF figure-matching reading vs Fig 4; diagnostic, not a pass rule", **brief(g2d)),
        ),
        gomez_band_cells=dict(G1=g1["cells"], G2=g2["cells"], G2_diag=g2d["cells"]),
        karpasitis_rules=krules,
    )
    (HERE / "results" / "summary.json").write_text(json.dumps(summary, indent=1))

    FIGDIR.mkdir(parents=True, exist_ok=True)
    for m in METRICS:
        grid_fig(gs, m, G_KINDS, G_LAMS, G_DELTAS, f"{m}, Gomez et al. set-up (distance form, median and 5-95%)", FIGDIR / f"spatial_behaviour_gomez_{m.lower()}.png",
                 readings={"lam": readings["lam"], **{d: readings["fig2_spaef"][str(d)] for d in G_DELTAS}} if m == "SPAEF" else None)
        grid_fig(ks, m, K_KINDS, K_LAMS, K_DELTAS, f"{m}, Karpasitis et al. set-up (distance form, median and 5-95%)", FIGDIR / f"spatial_behaviour_karpasitis_{m.lower()}.png")
    # WASPAEF vs Fig 4
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.2), sharex=True, squeeze=False)
    for i, d in enumerate(G_DELTAS):
        for j, rho in enumerate(RHOS):
            ax = axes[i][j]
            for m, c, lab in (("WASPAEF", "#1f77b4", "WASPAEF library (median, 5-95%)"), ("WASPAEF_figure_reading", "#d95f02", "figure-matching reading (not library)")):
                med = [gs[("normal", m, rho, d, lam)]["median"] for lam in G_LAMS]
                ax.fill_between(G_LAMS, [gs[("normal", m, rho, d, lam)]["p5"] for lam in G_LAMS], [gs[("normal", m, rho, d, lam)]["p95"] for lam in G_LAMS], color=c, alpha=0.2, lw=0)
                ax.plot(G_LAMS, med, "-o", ms=3, color=c, label=lab)
            ax.plot(readings["lam"], readings["fig4_waspaef"][str(d)][str(rho)], "k^", ms=5, label="Fig. 4 reading (+-0.05)")
            ax.set_yscale("log")
            if i == 0:
                ax.set_title(f"rho = {rho}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"delta = {d}\n(lower is better, log scale)", fontsize=9)
            if i == 2:
                ax.set_xlabel("lambda (std ratio)", fontsize=9)
            ax.tick_params(labelsize=8)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("WASPAEF vs Gomez et al. Fig. 4 (undisturbed)", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(FIGDIR / "spatial_behaviour_waspaef_vs_fig4.png", dpi=130)
    plt.close(fig)

    print(f"run time {time.time() - t0:.1f} s; library warnings: {warn_counts}")
    for k, g in (("G1", g1), ("G2", g2), ("G2-diag", g2d)):
        print(f"{k}: {g['passed_cells']}/{g['total_cells']} cells in band, largest miss {g['largest_miss']:.3f}")
    for rid, r in krules.items():
        print(f"{rid}: {'PASS' if r['passed'] else 'FAIL'}  {r['label']}")


if __name__ == "__main__":
    main()
