# Metric-robustness experiment

Picks one metric output per question (bias, spread, distribution, pattern, error size, overall) that behaves correctly on these 40 synthetic cells. Nothing here is imported by the package, and nothing in `experiments/metric_selection` or `experiments/spatial_behaviour` is changed.

Rerun (needs numpy, scipy, pandas):

    cd experiments/metric_robustness
    python run.py                  # seeds 1000-1499; writes results/raw.csv.gz, timing.csv, wall_seconds.txt
    python analyse.py              # writes results/summary.json, failed_cells_by_output.csv
    python run.py --calibration    # seeds 100-109, files prefixed calibration_
    python analyse.py --calibration

Options for run.py: `--seeds 500 --seed-start 1000 --workers N --calibration`. All draws are seeded, so reruns give identical numbers. Seeds 0-39 belong to the earlier version and are not reused.

This is an elimination screen. An output that is the property a question defines (MB for mean bias, an SD ratio for spread, a rank correlation for order) passes by algebra; `passes_by_construction` in `summary.json` lists them. The screen shows which other candidates are undefined, have the wrong sign, or move under damages they should ignore.

Design:
- 40 cells: 4 arrangements (unordered, series, profile, map), 2 sizes each, 5 marginals (normal, skewed, heavy, zeros, bounded). A latent Gaussian field is mapped to the marginal (Cario and Nelson 1997); map and profile fields use a Matern nu = 1.5 correlation (Gomez et al. 2024, https://doi.org/10.1002/joc.8619). A seeded affine map follows: scale 10^U(-2,2); centre s*U(-3,3) for normal and heavy, 0 for the others.
- Every damage changes one property of the raw values exactly (x observed, m mean, sd population SD): offset (mean, b*sd), amplitude (SD only), shape (skew with mean, SD and ranks kept; the skew parameter is capped per pair at 3/max|z|), noise (observed values reassigned by the rank of a noisy latent field, fresh noise for every level), shift (one common overlap for all lags and the reference), local (10 % of points get L*sd), unbalanced (60 % of points +M*sd, 40 % -M*sd, net 0.2*M*sd), mixed (half +M*sd, half -M*sd, mean kept), error scaling (errors of the noise 0.6 pair). Predictions may leave the natural support of the marginal; `summary.json` gives the share.
- Rules R1 (finite in 99 % of pairs at every damage level), R2 (two-point reaction in 90 % of seeds; bias also checks the sign at every signed level), R3 (median over seeds of the ratio of the shift under each level of a must-ignore damage to the shift under the largest target level is at most 0.1; NaN or no target movement fails). The thresholds 0.99, 0.90 and 0.1 are choices, not literature values.
- Outputs equal within 1e-9 relative on every pair form one candidate. Spread candidates include every tuple component that is an SD ratio, checked numerically.
- Winner per question: fewest failed cells, then highest worst-case R2 share, otherwise a tie for the user to decide.

Files: `generate.py` (cells, latent fields, marginals, damages), `run.py` (every metric output with an ideal value for every pair), `analyse.py` (rules and winners). Recipe tests: `tests/test_metric_robustness_recipes.py`.

Raw outputs are not in git (`results/*.csv.gz`). Tracked: `summary.json`, `failed_cells_by_output.csv`, `timing.csv`, `wall_seconds.txt` and the calibration versions of the same files.
