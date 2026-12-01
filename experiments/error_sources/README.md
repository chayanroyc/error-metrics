# error_sources validation experiment

Checks `error_metrics.error_sources` on synthetic hourly series with a known injected error. Method and results: `docs/error-sources.md`. Nothing here is imported by the package.

Rerun (about 20 seconds; needs numpy and the package):

    cd experiments/error_sources
    python run.py        # writes results/raw.csv (not in git) and results/summary.json

Files: `generate.py` (60 days of hourly observations: diurnal cycle, three synoptic waves, AR(1) noise; the recipes for every case), `run.py` (runs 20 seeds per case and applies the pass rules). The pass rules are constants at the top of `run.py`. They were written before the first run and were not changed afterwards. Every case was run with `warnings` turned into errors, so a `MetricWarning` would stop the run.

Cases: single sources at three sizes each (lag 1, 2, 4 steps; bias 0.25, 0.5, 1.0 SD of the observations; slope 0.6, 0.8, 1.2; saturation at the 60th, 45th and 30th percentile of the observations; heavy-tailed errors; plain noise), three pairs (lag plus bias, slope plus saturation, spikes plus noise) five traps (pure autocorrelated noise, noise growing with the level, trend plus lag, a lag that flips sign halfway, a series of 100 points), two unrelated-predictions traps (smooth series from the same generator, white noise) and a true 2-step lag plus white noise at 0.25, 0.5 and 1.0 SD. The unrelated and noisy-lag rules were committed before the bootstrap lag guard was implemented. The bootstrap runs unseeded in `run.py`, so counts can move by a seed or two. `posthoc_unrelated.py` and `posthoc_power.py` are post-hoc checks outside the rules.

Known limits of the setup (also in the docs): the observations are the truth, so the single-source cases contain no other error and are close to exact; the three sizes of noise and of heavy-tailed errors differ only by a scale factor and use the same random numbers, so their shares are identical by construction; saturation is clipped and then matched to the mean and SD of the observations.

## Generator bug found after the first runs (trap_unrelated_smooth)

The trap "unrelated smooth predictions" built the predictions with `make_observations(other_seed)`, which also draws a **random diurnal phase** (`rng.uniform(0, 2 pi)`). So the "unrelated" predictions had the same 24 h cycle as the observations, shifted by up to 12 h: a real timing error, not an unrelated series. The pre-set rule "accepted non-zero lag in at most 1 of 20 seeds" was therefore invalid for that case. This was found after seeing the results (16 of 20 seeds accepted a non-zero lag, then called a failure of the method). It is a bug in the test series, not a tuning of the rule: the rule's intent (no lag for predictions with no timing relation) was fixed beforehand and is kept at the same threshold; what changes is the series that is supposed to have no timing relation.

Evidence from `results/raw.csv` of that run (seed: accepted lag, best-shift gain, diurnal phase offset in steps, positive = model late, computed from the two phases):
0: -8, 0.67, -10.3 | 1: +8, 0.75, +10.4 | 2: -5, 0.57, -4.9 | 3: +8, 0.72, +9.0 | 4: +7, 0.70, +7.3 | 5: -8, 0.71, -10.8 | 6: +6, 0.69, +6.3 | 7: 0, 0.00, +0.1 | 8: -3, 0.35, -3.0 | 9: 0, 0.02, +0.6 | 10: +8, 0.74, +7.9 | 11: +5, 0.52, +5.2 | 12: -7, 0.74, -6.5 | 13: +7, 0.61, +6.8 | 14: 0, 0.00, -0.1 | 15: +8, 0.70, +10.7 | 16: +8, 0.75, +9.3 | 17: 0, 0.01, -0.6 | 18: +6, 0.56, +6.2 | 19: -7, 0.70, -7.3.
Every accepted lag equals the rounded phase offset, clipped at +-8 (the search edge) when the offset is larger. The method found the real diurnal displacement. The earlier statements that unrelated smooth series get a "stable false lag" (and the surrogate guard that removed them) were drawn from this bug. The surrogate guard was still wrong on its own terms: it rejected true noisy lags.

Changes: (1) `trap_unrelated_smooth` now gives the predictions the observations' diurnal cycle exactly (same phase and amplitude); only the synoptic and AR(1) parts are independent draws; same rule, at most 1 of 20. (2) The old series is kept as its own case `trap_diurnal_phase_error`, with rules fixed before the rerun: where |offset| < max_lag, the accepted lag is within +-1 step of the rounded offset in at least 80% of those seeds (the request said 16 of 20; only about two thirds of the 20 seeds are in range, so it is read as 16/20 = 80%); where |offset| >= max_lag, the search-edge flag must be set in all those seeds. (3) A best shift at the search edge is no longer accepted as a lag (see the docs). (4) The bootstrap is seeded inside `run.py` (`seed=seed`), so runs are reproducible.
