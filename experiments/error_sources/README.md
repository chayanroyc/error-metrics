# error_sources validation experiment

Purpose: check `error_metrics.error_sources` on synthetic hourly series with known injected errors. The cases of `run.py` call `error_sources` without `near`. `near.py` checks the `near` argument. Method and results summary: `docs/error-sources.md`. Nothing here is imported by the package.

## Files

- `generate.py`: 60 days of hourly observations (diurnal cycle, three synoptic waves, AR(1) noise) and the recipe for every case.
- `near.py`: validation of the correlation check and of timing by real time (`error_sources(..., near=...)`) on synthetic data. It holds the case generators and the tags of the true causes, runs 100 runs per case and 30 runs per timing case (arguments: runs per case, runs per timing case), prints one line per case, and writes `results/near_summary.json` (per case and item: mean r, detection rate, pair rates; per timing case: rates of the right lag and the points kept). Run `python near.py` (about 4 minutes, 12 processes). Method and results: `docs/error-sources.md`.
- `run.py`: runs 20 seeds per case, applies the pass rules (constants at the top of the file) and writes `results/raw.csv` (not tracked) and `results/summary.json`. The share columns and the summary use the component keys `timing`, `bias`, `amplitude`, `nonlinearity` and `scatter`.

## Run

    cd experiments/error_sources
    python run.py        # about 20 seconds; needs numpy and the package

The bootstrap is seeded, so runs repeat exactly. Every case runs with warnings turned into errors.

## Cases

Sizes are in standard deviations (SD) of the observations.

- Single sources, three sizes each: lag 1, 2, 4 steps; bias 0.25, 0.5, 1.0 SD; slope 0.6, 0.8, 1.2; saturation at the 60th, 45th, 30th percentile (clipped, then matched to the observed mean and SD); heavy-tailed errors; plain noise.
- Plain ceilings (clipped at the 90th, 75th, 60th percentile, not rescaled), with and without white noise of 0.25 SD: the note on a curve must appear. Slope 0.6 or bias 0.5 SD plus noise: it must not. Slope 0.6 plus autocorrelated noise in short series (400 seeds): report only.
- Pairs: lag + bias, slope + saturation, spikes + noise.
- True lag of 2 steps plus white noise at 0.25, 0.5 and 1.0 SD.
- Unrelated predictions: white noise; a smooth series with the observations' diurnal cycle and independent synoptic and AR(1) components.
- Diurnal phase error: predictions with the observations' cycle in a random phase (offset up to 12 h).
- Traps: pure autocorrelated noise, noise growing with level, trend + lag, lag flipping sign halfway (+2 then -2), 100 points.

## Results (138 of 140 checks pass)

See the table in `docs/error-sources.md` and `results/summary.json` (per-case shares, lag counts, rule values). Two checks are not met. In the saturation case at the 30th percentile, amplitude takes 13 percent of the MSE (limit 10 percent), non-linearity 87 percent. For a ceiling that cuts off the highest 10 percent plus noise of 0.25 SD, the note on a curve appears in 15 of 20 seeds (at least 19 needed).

## Changes

- `c4d362c`: added the unrelated-predictions cases and rule (non-zero lag accepted in at most 1 of 20 seeds).
- `69d89a7`: added the noisy-lag cases and rules (lag 2 found in at least 16 of 20 seeds at 0.25 and 0.5 SD; 1.0 SD reported only).
- `441d928`: the unrelated smooth series now shares the observations' diurnal cycle (it previously had a random diurnal phase, so its predictions carried a timing error); the random-phase series became the diurnal phase error case (accepted lag within 1 step of the phase offset in at least 80 percent of seeds with offset under 8 steps; search-edge flag in all seeds with offset of 8 steps or more); the bootstrap is seeded.

Limits: the single-source cases contain no other error; the three sizes of noise and of heavy-tailed errors differ by a scale factor only and share random numbers.
