# error_sources validation experiment

Checks `error_metrics.error_sources` on synthetic hourly series with a known injected error. Method and results: `docs/error-sources.md`. Nothing here is imported by the package.

Rerun (about 20 seconds; needs numpy and the package):

    cd experiments/error_sources
    python run.py        # writes results/raw.csv (not in git) and results/summary.json

Files: `generate.py` (60 days of hourly observations: diurnal cycle, three synoptic waves, AR(1) noise; the recipes for every case), `run.py` (runs 20 seeds per case and applies the pass rules). The pass rules are constants at the top of `run.py`. They were written before the first run and were not changed afterwards. Every case was run with `warnings` turned into errors, so a `MetricWarning` would stop the run.

Cases: single sources at three sizes each (lag 1, 2, 4 steps; bias 0.25, 0.5, 1.0 SD of the observations; slope 0.6, 0.8, 1.2; saturation at the 60th, 45th and 30th percentile of the observations; heavy-tailed errors; plain noise), three pairs (lag plus bias, slope plus saturation, spikes plus noise) five traps (pure autocorrelated noise, noise growing with the level, trend plus lag, a lag that flips sign halfway, a series of 100 points), two unrelated-predictions traps (smooth series from the same generator, white noise) and a true 2-step lag plus white noise at 0.25, 0.5 and 1.0 SD. The unrelated and noisy-lag rules were committed before the bootstrap lag guard was implemented. The bootstrap runs unseeded in `run.py`, so counts can move by a seed or two. `posthoc_unrelated.py` and `posthoc_power.py` are post-hoc checks outside the rules.

Known limits of the setup (also in the docs): the observations are the truth, so the single-source cases contain no other error and are close to exact; the three sizes of noise and of heavy-tailed errors differ only by a scale factor and use the same random numbers, so their shares are identical by construction; saturation is clipped and then matched to the mean and SD of the observations.
