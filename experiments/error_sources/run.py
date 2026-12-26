"""Run the error_sources validation and apply the pass rules.

Pass rules are the constants below. Run from this folder:  python run.py
Writes results/raw.csv (not in git) and results/summary.json.
"""

import csv
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[2]))
from generate import CASES, MAX_LAG, N_SEEDS, COMPONENTS, make_observations, phase_offset_steps  # noqa: E402
from error_metrics import error_sources  # noqa: E402

# ---- Pass rules -------------------------------------------------
RIGHT_MIN = 0.80        # single or pair: expected components together take >= 80% of the MSE (mean over seeds)
EACH_RIGHT_MIN = 0.10   # pair: each expected component takes >= 10% (mean over seeds), unless only one is expected
LEAK_MAX = 0.10         # every component that is not expected takes <= 10% (mean over seeds)
LAG_SEEDS_MIN = 19      # of 20 seeds: accepted lag equals the injected lag (0 where none injected)
HEAVY_RATIO_MIN = 1.6   # median RMSE/MAE for heavy-tailed errors
MIXED_RATIO_MIN = 1.4   # median RMSE/MAE for spikes plus noise
NORMAL_RATIO_RANGE = (1.15, 1.40)  # median RMSE/MAE for plain and pure noise
PURE_NOISE_NONLIN_MAX = 0.02       # mean nonlinearity share
GROWING_NOISE_NONLIN_MAX = 0.05    # mean nonlinearity share
TREND_LAG_BIAS_MAX = 0.10          # trend + lag: mean bias share
FLIP_ZERO_SEEDS_MIN = 18           # lag that changes sign halfway: lag 0 accepted in >= 18 of 20 seeds
SHORT_LAG_SEEDS_MIN = 16           # n = 100: lag 2 recovered in >= 16 of 20 seeds
UNRELATED_NONZERO_MAX = 1           # unrelated predictions (smooth series with the same diurnal cycle, or white noise): accepted non-zero lag in at most 1 of 20 seeds
NOISY_LAG_SEEDS_MIN = 16               # true 2-step lag plus white noise at 0.25 and 0.5 SD: lag 2 accepted in >= 16 of 20 seeds; 1.0 SD is report only
PHASE_ERROR_IN_RANGE_SHARE = 0.80     # diurnal phase error with |offset| < max_lag: accepted lag within +-1 step of the offset in >= 80% of those seeds
                                                                           # |offset| >= max_lag: the search-edge flag must be present in ALL such seeds
CURVE_NOTE_SEEDS_MIN = 19          # of 20 seeds: the note on a curve is present for a plain ceiling, absent without a curve
SUM_TOL = 1e-9                     # components add up to MSE (relative)
# -----------------------------------------------------------------------------------------


def run_case(name, spec):
    rows = []
    for seed in range(spec.get("seeds", N_SEEDS)):
        o = make_observations(seed, spec["n"])
        if spec.get("trend"):
            o = o + spec["trend"] * np.arange(o.size)
        rng = np.random.default_rng(10_000 + seed)
        p = spec["build"](o, rng, float(o.std()), seed=seed) if spec.get("needs_seed") else spec["build"](o, rng, float(o.std()))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = error_sources(p, o, max_lag=MAX_LAG if spec["n"] > 100 else 4, seed=seed)
        total = sum(r.components.values())
        rows.append(dict(case=name, seed=seed, lag=r.lag, best_lag=r.best_lag, at_edge=int(r.lag_at_edge), offset=phase_offset_steps(seed) if spec.get("trap") == "phase_error" else float("nan"), lag_gain=r.lag_gain, mse=r.mse,
                         sum_error=abs(total - r.mse) / r.mse if r.mse > 0 else 0.0,
                         curve_note=int(any("read bias, amplitude and nonlinearity together" in note for note in r.notes)),
                         ratio=r.outlier_ratio, slope=r.slope, bias=r.bias,
                         **{f"share_{k}": r.shares[k] for k in COMPONENTS}))
    return rows


def check(name, spec, rows):
    """Return a list of (rule, passed, detail)."""
    mean = {k: float(np.mean([r[f"share_{k}"] for r in rows])) for k in COMPONENTS}
    lags = [r["lag"] for r in rows]
    ratios = [r["ratio"] for r in rows]
    med_ratio = float(np.median(ratios))
    out = []
    out.append(("components sum to MSE", max(r["sum_error"] for r in rows) <= SUM_TOL, f"max relative error {max(r['sum_error'] for r in rows):.2e}"))
    expect = spec["expect"]
    kind, trap = spec["kind"], spec.get("trap")
    injected = spec["lag"] if spec["lag"] is not None else 0
    n_ok = sum(l == injected for l in lags)

    if kind == "ceiling":
        want = spec["curve_note"]
        right = sum(r["curve_note"] == want for r in rows)
        if spec.get("report_only"):
            out.append(("curve note by chance (report only, no rule)", True, f"{len(rows) - right} of {len(rows)}"))
        else:
            out.append((f"curve note {'present' if want else 'absent'} in >= {CURVE_NOTE_SEEDS_MIN} of {N_SEEDS} seeds",
                        right >= CURVE_NOTE_SEEDS_MIN, f"{right} of {N_SEEDS}"))
    elif kind in ("single", "pair"):
        right = sum(mean[k] for k in expect)
        out.append(("expected components >= 80%", right >= RIGHT_MIN, f"{right:.3f}"))
        if len(expect) > 1:
            low = min(mean[k] for k in expect)
            out.append(("each expected component >= 10%", low >= EACH_RIGHT_MIN, f"smallest {low:.3f}"))
        wrong = {k: mean[k] for k in COMPONENTS if k not in expect}
        worst = max(wrong, key=wrong.get)
        out.append(("each wrong component <= 10%", wrong[worst] <= LEAK_MAX, f"worst {worst} {wrong[worst]:.3f}"))
        out.append((f"lag == {injected} in >= {LAG_SEEDS_MIN} of {N_SEEDS} seeds", n_ok >= LAG_SEEDS_MIN, f"{n_ok} of {N_SEEDS}"))
        kind_out = spec.get("outlier")
        if kind_out == "heavy":
            out.append(("RMSE/MAE median >= 1.6", med_ratio >= HEAVY_RATIO_MIN, f"{med_ratio:.2f}"))
        elif kind_out == "heavy_mixed":
            out.append(("RMSE/MAE median >= 1.4", med_ratio >= MIXED_RATIO_MIN, f"{med_ratio:.2f}"))
        elif kind_out == "normal":
            lo, hi = NORMAL_RATIO_RANGE
            out.append(("RMSE/MAE median in 1.15-1.40", lo <= med_ratio <= hi, f"{med_ratio:.2f}"))
    elif trap == "pure_noise":
        out.append(("nonlinearity share <= 2%", mean["nonlinearity"] <= PURE_NOISE_NONLIN_MAX, f"{mean['nonlinearity']:.4f}"))
        out.append((f"lag 0 in >= {LAG_SEEDS_MIN} of {N_SEEDS} seeds", n_ok >= LAG_SEEDS_MIN, f"{n_ok} of {N_SEEDS}"))
        lo, hi = NORMAL_RATIO_RANGE
        out.append(("RMSE/MAE median in 1.15-1.40", lo <= med_ratio <= hi, f"{med_ratio:.2f}"))
    elif trap == "unrelated":
        nz = sum(l != 0 for l in lags)
        out.append((f"accepted non-zero lag in <= {UNRELATED_NONZERO_MAX} of {N_SEEDS} seeds", nz <= UNRELATED_NONZERO_MAX, f"{nz} of {N_SEEDS}"))
    elif trap == "noisy_lag":
        if spec.get("report_only"):
            out.append((f"lag 2 found in {n_ok} of {N_SEEDS} seeds (report only, no rule)", True, f"{n_ok} of {N_SEEDS}"))
        else:
            out.append((f"lag 2 in >= {NOISY_LAG_SEEDS_MIN} of {N_SEEDS} seeds", n_ok >= NOISY_LAG_SEEDS_MIN, f"{n_ok} of {N_SEEDS}"))
    elif trap == "phase_error":
        inr = [r for r in rows if abs(r["offset"]) < MAX_LAG]
        outr = [r for r in rows if abs(r["offset"]) >= MAX_LAG]
        good = sum(abs(r["lag"] - round(r["offset"])) <= 1 for r in inr)
        out.append((f"accepted lag within +-1 step of the phase offset in >= {int(PHASE_ERROR_IN_RANGE_SHARE * 100)}% of in-range seeds",
                    len(inr) > 0 and good >= PHASE_ERROR_IN_RANGE_SHARE * len(inr), f"{good} of {len(inr)} in-range seeds"))
        flagged = sum(bool(r["at_edge"]) for r in outr)
        out.append(("search-edge flag in all out-of-range seeds", flagged == len(outr), f"{flagged} of {len(outr)} out-of-range seeds"))
    elif trap == "growing_noise":
        out.append(("nonlinearity share <= 5%", mean["nonlinearity"] <= GROWING_NOISE_NONLIN_MAX, f"{mean['nonlinearity']:.4f}"))
    elif trap == "trend_lag":
        out.append((f"lag 2 in >= {LAG_SEEDS_MIN} of {N_SEEDS} seeds", n_ok >= LAG_SEEDS_MIN, f"{n_ok} of {N_SEEDS}"))
        out.append(("timing share >= 80%", mean["timing"] >= RIGHT_MIN, f"{mean['timing']:.3f}"))
        out.append(("bias share <= 10%", mean["bias"] <= TREND_LAG_BIAS_MAX, f"{mean['bias']:.3f}"))
    elif trap == "lag_flip":
        zero = sum(l == 0 for l in lags)
        out.append((f"lag 0 in >= {FLIP_ZERO_SEEDS_MIN} of {N_SEEDS} seeds", zero >= FLIP_ZERO_SEEDS_MIN, f"{zero} of {N_SEEDS}"))
    elif trap == "short":
        out.append((f"lag 2 in >= {SHORT_LAG_SEEDS_MIN} of {N_SEEDS} seeds", n_ok >= SHORT_LAG_SEEDS_MIN, f"{n_ok} of {N_SEEDS}"))
    return out, mean, dict(lag_counts={int(k): int(v) for k, v in zip(*np.unique(lags, return_counts=True))}, median_ratio=med_ratio)


def main():
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    all_rows, summary = [], {}
    for name, spec in CASES.items():
        rows = run_case(name, spec)
        all_rows.extend(rows)
        rules, mean, extra = check(name, spec, rows)
        summary[name] = dict(kind=spec["kind"], expected=list(spec["expect"]), injected_lag=spec["lag"], mean_shares=mean,
                             rules=[dict(rule=r, passed=bool(p), value=d) for r, p, d in rules], **extra)
        print(name)
        for r, p, d in rules:
            print(f"   {'PASS' if p else 'FAIL'}  {r}: {d}")
    with open(out_dir / "raw.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    n_rules = sum(len(c["rules"]) for c in summary.values())
    n_pass = sum(r["passed"] for c in summary.values() for r in c["rules"])
    failed = [(n, r["rule"]) for n, c in summary.items() for r in c["rules"] if not r["passed"]]
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(dict(seeds=N_SEEDS, max_lag=MAX_LAG, rules_total=n_rules, rules_passed=n_pass, failed=failed, cases=summary), fh, indent=1)
    print(f"\n{n_pass} of {n_rules} rules passed")
    for n, r in failed:
        print(f"  FAILED: {n}: {r}")


if __name__ == "__main__":
    main()
