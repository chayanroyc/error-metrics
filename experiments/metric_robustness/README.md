# Metric-robustness experiment

Picks one metric output per question (bias, spread, distribution, pattern, error size, overall) that behaves correctly on these 40 synthetic cells. Nothing here is imported by the package, and nothing in `experiments/metric_selection` or `experiments/spatial_behaviour` is changed.

Rerun (needs numpy, scipy, pandas, joblib; run.py takes about 80 s for 40 seeds on 14 cores, analyse.py a few seconds):

    cd experiments/metric_robustness
    python run.py                  # writes results/raw.csv.gz, timing.csv, wall_seconds.txt
    python analyse.py              # writes results/summary.json, failed_cells_by_output.csv
    python run.py --calibration    # seeds 100-109, files prefixed calibration_
    python analyse.py --calibration

Options for run.py: `--seeds 40 --workers N --calibration`. All draws are seeded, so reruns give identical numbers.

Design:
- 40 cells: 4 arrangements (unordered, series, profile, map), 2 sizes each, 5 marginals (normal, skewed, heavy, zeros, bounded). A latent Gaussian field is mapped to the marginal (Cario and Nelson 1997); map and profile fields use a Matern nu = 1.5 correlation (Gomez et al. 2024, https://doi.org/10.1002/joc.8619).
- Damages: offset, amplitude and shape act on the latent field (ranks kept); noise reassigns the observed values by the rank of a noisy latent field; shift moves values along the order and scores both series on the overlap; error scaling multiplies the errors of the noise 0.6 pair. Every level of one (cell, seed) shares its random draws.
- Rules R1 (defined), R2 (reacts), R3 (ignores) per output, question and cell. Thresholds are constants at the top of `analyse.py`, fixed before results were read. R2 is a two-point rule per target damage and side: the smallest level must be farther from the ideal than the undamaged reference, and the largest level farther than the smallest, each in at least 90 % of seeds (bias also checks the sign at every b). The old step-by-step share is stored as a diagnostic only. The two-point rule, the overall [0]-only candidate list and the README-order tie step were set after the calibration run on seeds 100-109 and before the full run.
- The overall question uses only overall-score outputs: scalar metrics and component [0] of a tuple whose docstring names [0] as the metric itself.
- Winner order per question: fewest failed cells, fewest requires_* flags, lowest outlier sensitivity, scalar before tuple component, then the output listed first in the root README "I want to know..." row of the question. If no tied output is in that row, the result is a tie.

Files: `generate.py` (cells, latent fields, marginals, damages), `run.py` (every metric output with an ideal value for every pair), `analyse.py` (rules and winners). Recipe tests: `tests/test_metric_robustness_recipes.py`.

Raw outputs are not in git (`results/*.csv.gz`). Tracked: `summary.json`, `failed_cells_by_output.csv`, `timing.csv`, `wall_seconds.txt` and the calibration versions of the same files.
